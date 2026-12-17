#!/usr/bin/env python
"""Embedder lock for all-MiniLM-L6-v2 (frozen addressing embedder, D2).

Plan: TMT-UNIFIED-PLAN.md §4.2 (slot/query inputs <=128 wordpieces), §4.3
(frozen embedder), §8 Phase 0 deliverable 4 (license + max_seq_length verified,
MX150 forward latency measured, <=128-wordpiece inputs enforced), §11 D2.

What it verifies offline (no downloads, ever)
  * license          - from a LICENSE file or README front matter in the offline
                       model copy; recorded UNVERIFIED-OFFLINE when absent;
  * max_seq_length   - sentence_bert_config.json if present, else every limit
                       the copy does carry (tokenizer_config / config.json),
                       each recorded with its source;
  * <=128-wordpiece enforcement - a dependency-free BERT WordPiece tokenizer
                       over the copy's tokenizer.json/vocab.txt, and
                       :func:`enforce_max_wordpieces`, which raises
                       :class:`EmbedderInputTooLong` above the cap;
  * CPU forward latency - measured through onnxruntime when it is importable
                       and an ONNX export exists;
  * MX150 latency    - the exact measurement command is printed and recorded,
                       and the MX150 machine is probed over ssh for a model
                       copy; the measurement itself is not executed by this
                       tool. A latency number is never labelled 'mx150' when it
                       ran on a CPU provider ('mx150-host-cpu' instead).

Offline copies are searched in the standard caches (~/.cache/huggingface/hub,
~/.cache/torch/sentence_transformers) plus $TMT_EMBEDDER_DIR and any roots in
$TMT_MODEL_SEARCH_ROOTS (colon-separated). Nothing is installed or downloaded.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Cap enforced on every slot/query input (§4.2, §11).
MAX_WORDPIECES = 128

#: all-MiniLM-L6-v2's sentence-transformers max_seq_length (trained length is
#: 128; the plan's arithmetic uses 256 as the truncation limit). Not present in
#: the offline copies here, so it is recorded as not-verified-offline.
SBERT_TRUNCATION_WORDPIECES = 256

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

#: Upstream licence per the model card (must still be verified in a snapshot).
KNOWN_UPSTREAM_LICENSE = "Apache-2.0"

#: The MX150 host is named ``rima`` (Tailscale; user baku, root via root@rima).
MX150_SSH_HOST = os.environ.get("TMT_MX150_SSH", "baku@rima")

_SEARCH_ROOTS = (
    "~/.cache/huggingface/hub",
    "~/.cache/torch/sentence_transformers",
)


class EmbedderInputTooLong(ValueError):
    """An embedder input exceeds the locked wordpiece cap."""


# ---------------------------------------------------------------------------
# Offline model discovery (no network, bounded scan)
# ---------------------------------------------------------------------------


def _looks_like_minilm(path: Path) -> bool:
    """A MiniLM copy: bert config with hidden_size 384 and a tokenizer."""
    config = path / "config.json"
    if not config.is_file():
        return False
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if data.get("model_type") != "bert" or data.get("hidden_size") != 384:
        return False
    return (path / "tokenizer.json").is_file() or (path / "vocab.txt").is_file()


def _scan_root(root: Path, max_depth=6):
    """Bounded scan for MiniLM copies under ``root``."""
    found = []
    root = root.expanduser()
    if not root.is_dir():
        return found
    base_depth = len(root.parts)
    for dirpath, dirnames, _filenames in os.walk(root):
        path = Path(dirpath)
        depth = len(path.parts) - base_depth
        dirnames[:] = [d for d in dirnames if not d.startswith(".") or d == "snapshots"]
        if depth >= max_depth:
            dirnames[:] = []
        if _looks_like_minilm(path):
            found.append(path)
            dirnames[:] = []
    return found


def find_model_dirs():
    """Every offline MiniLM copy discoverable without the network."""
    candidates = []
    explicit = os.environ.get("TMT_EMBEDDER_DIR")
    if explicit:
        candidates.extend(Path(part) for part in explicit.split(os.pathsep) if part)
    for root in _SEARCH_ROOTS:
        candidates.extend(_scan_root(Path(root)))
    extra = os.environ.get("TMT_MODEL_SEARCH_ROOTS", "")
    for root in extra.split(os.pathsep):
        if root:
            candidates.extend(_scan_root(Path(root)))
    seen, unique = set(), []
    for path in candidates:
        resolved = str(path.expanduser().resolve())
        if resolved not in seen and _looks_like_minilm(path):
            seen.add(resolved)
            unique.append(path)
    return unique


# ---------------------------------------------------------------------------
# Dependency-free BERT WordPiece tokenizer
# ---------------------------------------------------------------------------


def _strip_accents(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch)
    )


def _is_punctuation(ch):
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(ch):
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


class WordPieceTokenizer:
    """Minimal BERT uncased tokenizer over a vocab (tokenizer.json or vocab.txt).

    Basic tokenization (lowercase, accent strip, whitespace + punctuation split,
    CJK split) then greedy longest-match WordPiece with ``##`` continuation.
    It returns content token ids only; [CLS]/[SEP] are the caller's business.
    """

    def __init__(self, vocab, unk_token="[UNK]", do_lower_case=True,
                 strip_accents=None, tokenize_chinese_chars=True,
                 continuing_prefix="##", max_chars_per_word=100):
        self.vocab = vocab
        self.unk_token = unk_token
        self.do_lower_case = do_lower_case
        self.strip_accents = strip_accents
        self.tokenize_chinese_chars = tokenize_chinese_chars
        self.continuing_prefix = continuing_prefix
        self.max_chars_per_word = max_chars_per_word

    @classmethod
    def from_model_dir(cls, model_dir):
        model_dir = Path(model_dir)
        tok_json = model_dir / "tokenizer.json"
        config = {}
        cfg_path = model_dir / "tokenizer_config.json"
        if cfg_path.is_file():
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        if tok_json.is_file():
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            model = data["model"]
            normalizer = data.get("normalizer") or {}
            vocab = model["vocab"]
            do_lower = normalizer.get("lowercase", config.get("do_lower_case", True))
            strip = normalizer.get("strip_accents", config.get("strip_accents"))
            prefix = model.get("continuing_subword_prefix", "##")
            return cls(
                vocab,
                unk_token=model.get("unk_token", "[UNK]"),
                do_lower_case=do_lower,
                strip_accents=strip,
                tokenize_chinese_chars=config.get("tokenize_chinese_chars", True),
                continuing_prefix=prefix,
            )
        vocab_path = model_dir / "vocab.txt"
        if vocab_path.is_file():
            vocab = {
                line: idx
                for idx, line in enumerate(
                    vocab_path.read_text(encoding="utf-8").splitlines()
                )
            }
            return cls(
                vocab,
                do_lower_case=config.get("do_lower_case", True),
                strip_accents=config.get("strip_accents"),
                tokenize_chinese_chars=config.get("tokenize_chinese_chars", True),
            )
        raise FileNotFoundError(f"no tokenizer.json or vocab.txt in {model_dir}")

    def _basic_tokens(self, text):
        text = "".join(
            " " if ch.isspace() else ch
            for ch in text
            if ch == "\t" or ch == "\n" or ch == "\r" or not unicodedata.category(ch).startswith("C")
        )
        if self.do_lower_case:
            text = text.lower()
        if self.strip_accents or (self.strip_accents is None and self.do_lower_case):
            text = _strip_accents(text)
        tokens = []
        for word in text.split():
            current = []
            for ch in word:
                if self.tokenize_chinese_chars and _is_cjk(ch):
                    if current:
                        tokens.append("".join(current))
                        current = []
                    tokens.append(ch)
                elif _is_punctuation(ch):
                    if current:
                        tokens.append("".join(current))
                        current = []
                    tokens.append(ch)
                else:
                    current.append(ch)
            if current:
                tokens.append("".join(current))
        return tokens

    def _wordpiece(self, token):
        if len(token) > self.max_chars_per_word:
            return [self.unk_token]
        pieces, start = [], 0
        while start < len(token):
            end, match = len(token), None
            while start < end:
                piece = token[start:end]
                if start > 0:
                    piece = self.continuing_prefix + piece
                if piece in self.vocab:
                    match = piece
                    break
                end -= 1
            if match is None:
                return [self.unk_token]
            pieces.append(match)
            start = end
        return pieces

    def tokenize(self, text):
        """Content wordpiece strings (no special tokens)."""
        out = []
        for token in self._basic_tokens(text):
            out.extend(self._wordpiece(token))
        return out

    def encode(self, text):
        """Content wordpiece ids (no special tokens)."""
        return [self.vocab.get(piece, self.vocab.get(self.unk_token, 0))
                for piece in self.tokenize(text)]

    def __call__(self, text):
        return self.encode(text)


class WhitespaceTokenizer:
    """Test double: one '' wordpiece'' per whitespace-separated word."""

    def __call__(self, text):
        return text.split()


def count_wordpieces(text, tokenize):
    """Number of wordpieces a tokenizer callable produces for ``text``."""
    return len(tokenize(text))


def enforce_max_wordpieces(text, tokenize, limit=MAX_WORDPIECES):
    """Return token ids, or raise :class:`EmbedderInputTooLong` above ``limit``.

    Every slot payload and retrieval query goes through this before it is
    embedded - text must never be silently truncated out of its key vector.
    """
    ids = tokenize(text)
    if len(ids) > limit:
        raise EmbedderInputTooLong(
            f"embedder input has {len(ids)} wordpieces > {limit}: "
            f"{text[:60]!r}{'...' if len(text) > 60 else ''}"
        )
    return ids


# ---------------------------------------------------------------------------
# Offline verification of licence and sequence limits
# ---------------------------------------------------------------------------


def verify_license(model_dir):
    """Look for a licence in the offline copy; never guess."""
    model_dir = Path(model_dir)
    for pattern in ("LICENSE*", "COPYING*", "NOTICE*"):
        for path in sorted(model_dir.glob(pattern)):
            return {"status": "VERIFIED-OFFLINE", "license": path.read_text(
                encoding="utf-8", errors="replace").splitlines()[0][:120],
                "source": str(path)}
    readme = model_dir / "README.md"
    if readme.is_file():
        head = readme.read_text(encoding="utf-8", errors="replace")[:4000]
        for line in head.splitlines():
            if line.strip().lower().startswith("license:"):
                return {"status": "VERIFIED-OFFLINE",
                        "license": line.split(":", 1)[1].strip(),
                        "source": str(readme)}
    return {
        "status": "UNVERIFIED-OFFLINE",
        "license": None,
        "known_upstream": KNOWN_UPSTREAM_LICENSE,
        "reason": "no LICENSE file or licence metadata in the offline copies",
        "verify_command": (
            "grep -i '^license' <snapshot>/README.md  # from the upstream model card, "
            "requires a network fetch - not done"
        ),
    }


def verify_limits(model_dir):
    """Report every sequence limit the copy carries, with its source."""
    model_dir = Path(model_dir)
    checks = []

    def record(field, expected, path, key):
        entry = {"field": field, "expected": expected, "path": str(path), "source": path.name}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
            value = data.get(key)
            if value is not None:
                entry["value"] = value
                entry["status"] = "VERIFIED-OFFLINE"
                checks.append(entry)
                return
        entry["value"] = None
        entry["status"] = "NOT-VERIFIED-OFFLINE"
        checks.append(entry)

    record("max_seq_length", SBERT_TRUNCATION_WORDPIECES,
           model_dir / "sentence_bert_config.json", "max_seq_length")
    record("model_max_length", None, model_dir / "tokenizer_config.json", "model_max_length")
    record("max_position_embeddings", None, model_dir / "config.json",
           "max_position_embeddings")
    return checks


def encoder_version_hash(model_dir):
    """Stable hash of everything that defines the address space (D2).

    Covers weights exports, tokenizer files, model config, the pooling rule and
    the L2-normalisation step - not just the model name. Any covered file added,
    removed, or changed changes the hash; every store key is stamped with it.
    """
    import hashlib

    model_dir = Path(model_dir)
    patterns = (
        "*.onnx", "*.safetensors", "*.bin", "*.pt",
        "tokenizer.json", "vocab.txt", "tokenizer_config.json", "config.json",
        "sentence_bert_config.json", "modules.json", "1_Pooling/*",
    )
    digest = hashlib.sha256()
    covered = []
    for pattern in patterns:
        for path in sorted(model_dir.rglob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(model_dir).as_posix()
            digest.update(rel.encode("utf-8"))
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            covered.append(rel)
    pooling, normalize = "mean", "l2"
    digest.update(f"pooling={pooling};normalize={normalize}".encode("utf-8"))
    return {
        "encoder_version_hash": digest.hexdigest(),
        "pooling": pooling,
        "normalize": normalize,
        "covered_files": covered,
    }


# ---------------------------------------------------------------------------
# Latency measurement
# ---------------------------------------------------------------------------


def select_providers(requested_device, available_providers):
    """Choose onnxruntime providers and the honest label for what will run.

    ``requested_device`` is what the CLI asked for (cpu|mx150). A GPU label
    requires a CUDA provider: on the MX150 host without one the honest label is
    ``mx150-host-cpu`` (the laptop's CPU, not its GPU).

    This only sees what the build advertises; the final label must be
    reconciled with the session's initialized providers via
    :func:`resolve_device_label`.
    """
    available = list(available_providers)
    if requested_device == "mx150" and "CUDAExecutionProvider" in available:
        return {
            "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "device_label": "mx150-gpu",
        }
    if requested_device == "mx150":
        return {
            "providers": ["CPUExecutionProvider"],
            "device_label": "mx150-host-cpu",
            "note": "CUDAExecutionProvider unavailable: measures the MX150 host's CPU",
        }
    return {"providers": ["CPUExecutionProvider"], "device_label": "cpu"}


def resolve_device_label(requested_device, initialized_providers, available_providers=()):
    """Correct the requested-device label with what a session actually initialized.

    ``get_available_providers()`` is optimistic: a CUDA provider can fail to
    initialize and onnxruntime silently falls back to CPU, so the honest label
    comes from ``InferenceSession.get_providers()``. A ``mx150-gpu`` label is
    never kept without an initialized CUDA provider; the fallback is labelled
    ``mx150-host-cpu`` and explained in ``warning``.
    """
    initialized = list(initialized_providers)
    available = list(available_providers)
    choice = select_providers(requested_device, available)
    label = choice["device_label"]
    warning = None
    if (
        requested_device == "mx150"
        and label == "mx150-gpu"
        and "CUDAExecutionProvider" not in initialized
    ):
        label = "mx150-host-cpu"
        warning = (
            "requested mx150-gpu but the session initialized only "
            f"{initialized or ['<none>']}; CUDAExecutionProvider failed to "
            "initialize and onnxruntime fell back - this latency is the MX150 "
            "host's CPU, not its GPU"
        )
    return {
        "device_label": label,
        "providers": initialized,
        "providers_requested": choice["providers"],
        "providers_available": available,
        "warning": warning,
    }


def _sample_text(length):
    """A deterministic text of exactly ``length`` whitespace tokens."""
    words = ("the quick brown fox jumps over the lazy dog while memory keeps "
             "every address stable across the whole life of the system").split()
    return " ".join(words[i % len(words)] for i in range(length))


def _find_onnx(model_dir):
    model_dir = Path(model_dir)
    files = sorted(model_dir.rglob("*.onnx"))
    if not files:
        return None
    # Prefer an unquantized export (fp32) over a quantized one.
    files.sort(key=lambda p: ("quant" in p.name.lower(), len(p.name), str(p)))
    return files[0]


def measure_latency(model_dir, device="cpu", lengths=(32, 64, 128), repeats=20):
    """Forward latency through onnxruntime if an ONNX export + loader exist.

    ``device`` is the requested machine label; the result's ``device`` field
    records what actually ran, reconciled from the session's initialized
    providers (see :func:`resolve_device_label`).
    """
    model_dir = Path(model_dir)
    onnx = _find_onnx(model_dir)
    if onnx is None:
        return {"status": "PENDING", "reason": "no ONNX export in the offline copy",
                "command": "python tools/check_embedder.py --latency-only"}
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {
            "status": "PENDING",
            "reason": f"ImportError: {exc}",
            "command": (
                "PYTHONPATH=<onnxruntime site-packages> python tools/check_embedder.py "
                "--latency-only"
            ),
        }
    import numpy as np

    tokenizer = WordPieceTokenizer.from_model_dir(model_dir)
    try:
        available = ort.get_available_providers()
    except AttributeError:
        available = ["CPUExecutionProvider"]
    choice = select_providers(device, available)
    session = ort.InferenceSession(str(onnx), providers=choice["providers"])
    try:
        initialized = list(session.get_providers())
    except AttributeError:  # very old onnxruntime without get_providers
        initialized = list(choice["providers"])
    resolved = resolve_device_label(device, initialized, available)
    input_names = {i.name for i in session.get_inputs()}
    results = {}
    for length in lengths:
        ids = enforce_max_wordpieces(_sample_text(length), tokenizer)
        cls_id, sep_id = tokenizer.vocab.get("[CLS]"), tokenizer.vocab.get("[SEP]")
        if cls_id is not None and sep_id is not None:
            ids = [cls_id, *ids, sep_id]  # the real pipeline runs L + 2 positions
        arr = np.array([ids], dtype=np.int64)
        feed = {"input_ids": arr, "attention_mask": np.ones_like(arr)}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(arr)
        for _ in range(3):
            session.run(None, feed)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            session.run(None, feed)
            times.append((time.perf_counter() - start) * 1000.0)
        times.sort()
        results[str(length)] = {
            "p50_ms": round(times[len(times) // 2], 3),
            "min_ms": round(times[0], 3),
            "repeats": repeats,
        }
    return {
        "status": "MEASURED",
        "device": resolved["device_label"],
        "device_requested": device,
        "providers": resolved["providers"],
        "providers_requested": resolved["providers_requested"],
        "providers_available": resolved["providers_available"],
        "loader": f"onnxruntime {ort.__version__} ({', '.join(resolved['providers'])})",
        "model_file": str(onnx),
        "encoder": encoder_version_hash(model_dir),
        "latency": results,
        "warning": resolved["warning"],
        "note": (
            "device is what actually ran (a GPU label requires an initialized CUDA "
            f"provider, not merely an available one); onnx file {onnx.name!r}, "
            f"quantized by name: {'quant' in onnx.name.lower()}"
        ),
    }


def mx150_latency_command(model_dir=None):
    """Exact command that measures the MX150 forward latency once a copy exists."""
    remote_dir = "~/models/all-MiniLM-L6-v2"
    local_dir = str(model_dir) if model_dir else "<offline model dir>"
    return (
        f"scp -rq {local_dir} {MX150_SSH_HOST}:{remote_dir} && "
        f"scp -q tools/check_embedder.py {MX150_SSH_HOST}:~/tmt3/tools/ && "
        f"ssh {MX150_SSH_HOST} 'TMT_EMBEDDER_DIR={remote_dir} "
        f"python3 ~/tmt3/tools/check_embedder.py --latency-only --device mx150'"
    )


def probe_mx150(model_dir=None):
    """Probe the MX150 machine for an offline model copy.

    Records the exact measurement command and any remote candidates. The
    measurement itself is not executed here: it needs onnxruntime on the remote
    host. Status stays PENDING with the probe evidence.
    """
    command = mx150_latency_command(model_dir)
    find_cmd = (
        f"ssh -o BatchMode=yes -o ConnectTimeout=10 {MX150_SSH_HOST} "
        "'find ~ -maxdepth 8 -type d \\( -iname \"*minilm*\" -o -iname \"*sentence-transformers*\" \\) "
        "2>/dev/null | head -5'"
    )
    try:
        proc = subprocess.run(
            find_cmd, shell=True, capture_output=True, text=True, timeout=40
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "PENDING", "reason": f"ssh probe failed: {exc}",
                "command": command, "search_command": find_cmd}
    if proc.returncode != 0:
        return {"status": "PENDING", "reason": f"ssh probe failed: {proc.stderr.strip()}",
                "command": command, "search_command": find_cmd}
    remote_hits = [line for line in proc.stdout.splitlines() if line.strip()]
    return {
        "status": "PENDING",
        "reason": (
            "no all-MiniLM copy on the MX150 machine"
            if not remote_hits
            else "copy found remotely, but the measurement was not executed by this run"
        ),
        "remote_candidates": remote_hits,
        "command": command,
        "search_command": find_cmd,
        "note": "executed only when a copy is present remotely; nothing is downloaded",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_report(run_remote=True):
    candidates = find_model_dirs()
    report = {
        "tool": "check_embedder",
        "plan": "TMT-UNIFIED-PLAN.md §4.2/§4.3 + §8 Phase 0 deliverable 4 + §11 D2",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": MODEL_ID,
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "max_wordpieces": MAX_WORDPIECES,
        "search_roots": list(_SEARCH_ROOTS),
        "candidates": [str(path) for path in candidates],
    }
    if not candidates:
        report.update({
            "status": "PENDING",
            "reason": "no offline all-MiniLM-L6-v2 copy found",
            "command": (
                "TMT_EMBEDDER_DIR=<model dir> python tools/check_embedder.py  # "
                "or place a snapshot in ~/.cache/huggingface/hub - never downloaded by this tool"
            ),
        })
        report["mx150"] = probe_mx150(None) if run_remote else {
            "status": "PENDING", "reason": "ssh probe skipped", "command": mx150_latency_command()
        }
        return report
    model_dir = candidates[0]
    tokenizer = WordPieceTokenizer.from_model_dir(model_dir)
    report.update({
        "status": "MEASURED",
        "selected": str(model_dir),
        "license": verify_license(model_dir),
        "limits": verify_limits(model_dir),
        "enforcement": {
            "max_wordpieces": MAX_WORDPIECES,
            "tokenizer": type(tokenizer).__name__,
            "vocab_size": len(tokenizer.vocab),
            "sample_counts": {
                str(n): count_wordpieces(_sample_text(n), tokenizer) for n in (32, 64, 128)
            },
            "note": "content wordpieces; [CLS]/[SEP] add 2, still under the 256 truncation limit",
        },
        "latency_cpu": measure_latency(model_dir),
        "encoder": encoder_version_hash(model_dir),
    })
    report["mx150"] = probe_mx150(model_dir) if run_remote else {
        "status": "PENDING", "reason": "ssh probe skipped", "command": mx150_latency_command(model_dir)
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latency-only", action="store_true",
                        help="measure latency on $TMT_EMBEDDER_DIR and print it")
    parser.add_argument("--device", choices=["cpu", "mx150"], default="cpu",
                        help="what the latency number should be labelled: cpu, or "
                             "mx150 (labelled mx150-host-cpu unless a CUDA provider "
                             "is actually available)")
    parser.add_argument("--no-ssh", action="store_true", help="skip the MX150 ssh probe")
    args = parser.parse_args(argv)
    if args.latency_only:
        dirs = find_model_dirs()
        if not dirs:
            print(json.dumps({"status": "PENDING",
                              "reason": "set TMT_EMBEDDER_DIR to an offline model copy"}))
            return 2
        result = measure_latency(dirs[0], device=args.device)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "MEASURED" else 2
    report = build_report(run_remote=not args.no_ssh)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
