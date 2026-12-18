#!/usr/bin/env python
"""Track 4M life runner (W-M2): arms (i)-(vi), the 22-life schedule, headroom gate.

Plan: TMT-UNIFIED-PLAN.md §8 Phase 4 (the "4M" paragraph) and §7.1 ruler 6
(headroom gate); swarm plan tmt3-phase2-4m-swarm.md (Track 4M).

Arms (exactly §8 Phase 4, labels kept)
-------------------------------------
(i)    naive fine-tune                        rank-16 LoRA, new domain only, no replay, no store
(ii)   store-only                            retrieval read path, no parametric update
(iii)  replay single-LoRA                    new + replay mix, rank-16 single LoRA
(iv)   store + replay single-LoRA            as (iii) + store read path (canonical targets, rank 16)
(iv')  store + replay single-LoRA MATCHED    same target set, rank = 16 x K experts
(v)    store + oracle-routed LoRAs           K experts, rank 16 each, oracle routing
(vi)   joint-LoRA upper bound                order-free, capacity matched to the largest arm

The isolating arm (iv') is parameter-matched to (v): for K experts the routed
bank holds K x (per-expert rank-16 LoRA) parameters and (iv') is one adapter of
rank 16K on the same target set, so the trainable counts are equal by
construction (gated in tests/test_4m_life.py).

The 22-life schedule
--------------------
Sequential families (i)-(v): 5 families x 2 counterbalanced domain orders x 2
seeds = 20 lives; joint (vi) is order-free: 2 seeds -> 22 lives. (iv') is NOT a
separate life: it runs as a second sleep branch inside each (iv) life (same wake
stream, store, order and seed), so it is never pruned while the plan's 22-life
budget still holds. The run card records lives (22) and arm-runs (26).

Every life, evals included, spends from one :class:`TokenBudget` with a hard cap
of 15,000,000 tokens (:data:`TOKEN_CAP_PER_LIFE`); a config that asks for a
larger cap is rejected and an actual overrun raises :class:`TokenBudgetExceeded`.
The actual spend is recorded per life.

Probe quarantine is structural: probe facts and recall-query text are
pre-registered in a :class:`QuarantineGuard` before the stream is consumed, the
wake write path refuses probe/query items outright and every store/surprise
write re-checks the guard, so a probe can never enter either container - an
attempt raises :class:`QuarantineViolation` before any mutation.

Domains (with contamination risk, recorded in the run card)
-----------------------------------------------------------
synthetic     ``tmt3.data.synthetic.generate_stream`` facts - none
repo_docs     ``docs/*.md`` - niche repository text, zero contamination risk
wave2_sample  ``data/wave2_sample`` (public-domain books) - HIGH risk: almost
              certainly present in unknown pretraining corpora, so headroom
              there may be contamination-inflated; never claimed clean

Headroom gate (§7.1 ruler 6)
---------------------------
Run BEFORE any life, per domain: base-core CE vs joint-LoRA CE with
``headroom_gate(..., margin_se=5.0)`` from :mod:`tmt3.core.pretrained`. Domains
without headroom are dropped from the life schedule; every decision (keep/drop,
gap, threshold, SE, source, contamination risk) is recorded.

Metrics per life (per branch)
-----------------------------
gap_to_joint          primary: branch CE - joint reference CE per domain
retain                core-only / +store / +experts (post/pre CE ratio, >=0.90
                      passes; NaN = UNMEASURED, never a pass)
acquisition_split     store-path gain and parametric-path gain over core
no_regression         dCE <= max(+0.02 nats/B, 2 x pilot SE), via
                      :func:`tmt3.eval.cl_ruler.no_regression_verdict`

Modes
-----
``--dry-run``  (default) a tiny, locally CONSTRUCTED llama-style core (the real
               :class:`~tmt3.core.pretrained.PretrainedCore` classes, no
               checkpoint): the whole schedule runs in seconds on CPU.
``--core real``  the SmolLM2-135M path: requires ``--model-dir`` and a matching
               ``--tokenizer-json`` (a full HF tokenizer.json is detected and
               loaded through the installed ``tokenizers`` package, or through
               the self-contained BPE encoder here; a flat 256-entry byte -> id
               map is still accepted) and is NEVER executed by the tests.
               Nothing here downloads anything.

Usage
    python tools/run_4m_life.py --dry-run --out results/4m_life_dry.json
    # real path (selectable, not run in CI; needs the offline checkpoint):
    python tools/run_4m_life.py --core real --model-dir ~/models/SmolLM2-135M \\
        --tokenizer-json ~/models/SmolLM2-135M/tokenizer.json \\
        --out results/4m_life.json

Determinism: every life seeds torch from (life seed, life id, branch) and every
sampler is a local ``random.Random``; the same seed reproduces the schedule and
every dry-run metric exactly (gated).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from tmt3.config import hash_payload  # noqa: E402
from tmt3.core import pretrained  # noqa: E402
from tmt3.data.synthetic import generate_stream  # noqa: E402
from tmt3.eval.cl_ruler import no_regression_verdict  # noqa: E402
from tmt3.formats.lifelog import (  # noqa: E402
    MAX_PAYLOAD_TOKENS,
    SlotRecord,
    count_core_tokens,
)
from tmt3.store.embedding import HashingEmbedder  # noqa: E402
from tmt3.store.read_path import pack_context  # noqa: E402
from tmt3.store.slot_store import SlotStore, SurpriseBuffer  # noqa: E402

torch = pretrained.torch
nn = torch.nn if torch is not None else None
F = torch.nn.functional if torch is not None else None

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
#: Hard per-life token cap INCLUDING evals (§8 Phase 4). Not raisable.
TOKEN_CAP_PER_LIFE = 15_000_000
#: Canonical LoRA rank (D9 / §4.1).
LORA_RANK = 16
#: Default seed pair (>= 2 seeds for every headline).
DEFAULT_SEEDS = (0, 1)
#: Headroom margin: >= 5 x pilot SE (§7.1 ruler 6).
HEADROOM_MARGIN_SE = 5.0
#: NO-REGRESSION floor and SE multiplier (§7.1 ruler 2).
NO_REGRESSION_FLOOR = 0.02
NO_REGRESSION_SE_MULT = 2.0
#: RETAIN pass threshold (fork default, re-lockable).
RETAIN_THRESHOLD = 0.90
#: Item kinds that are quarantined from the store and the surprise buffer.
PROBE_KINDS = ("probe", "query")

#: Deterministic stand-in embedder (plumbing only, never a D2 measurement).
DEFAULT_EMBEDDER_NAME = "hashing"


def _require_torch(where: str) -> None:
    if torch is None:  # pragma: no cover - the gate runs with TMT_TORCH_SITE
        raise RuntimeError(
            f"{where} needs torch; set TMT_TORCH_SITE to the offline CPU build"
        )


def _seed_torch(*parts: Any) -> int:
    """Seed torch deterministically from the parts (stable sha256, never hash())."""
    digest = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**63)
    torch.manual_seed(seed)
    return seed


# ---------------------------------------------------------------------------
# arm table
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    """One §8 Phase 4 arm: label, runner name, and what it enables."""

    label: str
    name: str
    store: bool = False
    replay: bool = False
    trainable: bool = True
    routed_experts: bool = False
    order_free: bool = False
    #: "fixed16" (canonical rank-16) or "matched_k" (rank 16 x K, capacity-matched)
    rank_kind: str = "fixed16"
    description: str = ""

    def rank(self, k_experts: int) -> int:
        """LoRA rank of a single adapter for this arm (0 for non-parametric)."""
        if not self.trainable:
            return 0
        if self.routed_experts:
            return LORA_RANK
        if self.rank_kind == "matched_k":
            return LORA_RANK * int(k_experts)
        return LORA_RANK


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        "(i)", "naive_ft",
        description="naive fine-tune: rank-16 LoRA on the new domain only, no replay, no store",
    ),
    ArmSpec(
        "(ii)", "store_only", store=True, trainable=False,
        description="store-only: retrieval read path, no parametric update",
    ),
    ArmSpec(
        "(iii)", "replay_single_lora", replay=True,
        description="replay mix, rank-16 single LoRA",
    ),
    ArmSpec(
        "(iv)", "store_replay_single_lora", store=True, replay=True,
        description="store + replay mix, rank-16 single LoRA (canonical targets)",
    ),
    ArmSpec(
        "(iv')", "store_replay_single_lora_matched", store=True, replay=True,
        rank_kind="matched_k",
        description=(
            "store + replay single LoRA parameter-matched to (v): same target set, "
            "rank = 16 x K for K oracle experts"
        ),
    ),
    ArmSpec(
        "(v)", "store_oracle_experts", store=True, replay=True, routed_experts=True,
        description="store + oracle-routed rank-16 LoRAs, K experts",
    ),
    ArmSpec(
        "(vi)", "joint_lora", rank_kind="matched_k", order_free=True,
        description=(
            "joint-LoRA upper bound (order-free), capacity matched to the largest "
            "sequential arm"
        ),
    ),
)

ARM_BY_NAME: dict[str, ArmSpec] = {spec.name: spec for spec in ARMS}
ARM_NAMES: tuple[str, ...] = tuple(spec.name for spec in ARMS)
ARM_LABELS: tuple[str, ...] = tuple(spec.label for spec in ARMS)

#: The five sequential families of the schedule (iv' rides inside (iv)).
SEQUENTIAL_FAMILIES: tuple[str, ...] = tuple(
    spec.name
    for spec in ARMS
    if not spec.order_free and spec.name != "store_replay_single_lora_matched"
)
#: Branch hosted by each sequential family's life.
LIFE_BRANCHES: dict[str, tuple[str, ...]] = {
    name: (name,) for name in SEQUENTIAL_FAMILIES
}
LIFE_BRANCHES["store_replay_single_lora"] = (
    "store_replay_single_lora",
    "store_replay_single_lora_matched",
)


def arm_spec(name: str) -> ArmSpec:
    if name not in ARM_BY_NAME:
        raise KeyError(f"unknown arm {name!r}; known arms: {ARM_NAMES}")
    return ARM_BY_NAME[name]


# ---------------------------------------------------------------------------
# routed LoRA experts (K experts, oracle routing) - reuses LoRALinear
# ---------------------------------------------------------------------------
if torch is not None:

    class RoutedLoRAExperts(nn.Module):
        """K rank-16 LoRA experts over one frozen base; exactly one active.

        Each expert is a :class:`tmt3.core.pretrained.LoRALinear` on the SAME
        frozen base linear (shared weights), so expert k holds exactly the
        canonical ``(in + out) x rank`` trainable parameters and the bank holds
        ``K x`` that. Routing is oracle: the caller sets :attr:`active` from the
        domain, never from a learned router (arm (v) is the oracle upper bound).
        """

        def __init__(self, base: "nn.Linear", rank: int = LORA_RANK,
                     n_experts: int = 2) -> None:
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError(f"experts can only wrap nn.Linear, got {type(base).__name__}")
            if int(n_experts) < 1:
                raise ValueError(f"n_experts must be >= 1, got {n_experts!r}")
            self.base = base
            for param in base.parameters():
                param.requires_grad_(False)
            self.rank = int(rank)
            self.n_experts = int(n_experts)
            self.experts = nn.ModuleList(
                pretrained.LoRALinear(base, rank=rank) for _ in range(self.n_experts)
            )
            self.active = 0

        def forward(self, x):
            return self.experts[self.active](x)

        def parameter_count(self) -> int:
            """Trainable adapter parameters of the whole bank."""
            return int(sum(expert.parameter_count() for expert in self.experts))

        def per_expert_count(self) -> int:
            return int(self.experts[0].parameter_count())


def install_expert_banks(
    core: "nn.Module",
    rank: int = LORA_RANK,
    n_experts: int = 2,
    targets: tuple[str, ...] = pretrained.DEFAULT_LORA_TARGETS,
) -> dict[str, Any]:
    """Wrap every targeted linear with a :class:`RoutedLoRAExperts` bank."""
    _require_torch("install_expert_banks")
    banks: dict[str, Any] = {}
    for name, module in list(core.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in targets or not isinstance(module, nn.Linear):
            continue
        parent_name, _, _ = name.rpartition(".")
        parent = core.get_submodule(parent_name) if parent_name else core
        bank = RoutedLoRAExperts(module, rank=rank, n_experts=n_experts)
        setattr(parent, leaf, bank)
        banks[name] = bank
    return banks


def set_active_expert(banks: Mapping[str, Any], index: int) -> None:
    """Route every bank to expert ``index`` (oracle routing)."""
    for bank in banks.values():
        if not 0 <= int(index) < bank.n_experts:
            raise IndexError(f"expert index {index} out of range for {bank.n_experts} experts")
        bank.active = int(index)


def expert_bank_params(core: "nn.Module") -> list:
    """Every trainable parameter of the expert banks in ``core``."""
    return [p for p in core.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# core bundles: the fake dry-run core (constructed) and the real SmolLM2 path
# ---------------------------------------------------------------------------
#: Tiny llama-style config for the dry-run: the real PretrainedCore classes at
#: gate size, byte vocabulary so the byte tokenizer is exact. Never a checkpoint.
FAKE_CORE_CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 256,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}


@dataclass(frozen=True)
class ByteTokenizer:
    """Byte-level tokenizer: one id per UTF-8 byte (mod the vocab size)."""

    vocab_size: int = 256
    name: str = "byte"

    def encode(self, text: str) -> list[int]:
        return [b % self.vocab_size for b in str(text).encode("utf-8")]

    def provenance(self) -> dict:
        return {
            "kind": "byte",
            "path": None,
            "sha256": None,
            "vocab_size": int(self.vocab_size),
        }


def file_sha256(path: str | Path) -> str:
    """sha256 of a tokenizer file (recorded in the run card)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ByteMappingTokenizer:
    """256-entry byte -> id mapping, loaded from a JSON file.

    The byte-level core path: a JSON list of 256 ids, ``{"byte_to_id": [...]}``
    (optionally with ``"vocab_size"``), or a flat 256-entry ``{byte: id}`` map.
    """

    byte_to_id: tuple[int, ...]
    vocab_size: int
    name: str = "byte-mapping"
    path: str | None = None
    sha256: str | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "ByteMappingTokenizer":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping) and "byte_to_id" in raw:
            ids = raw["byte_to_id"]
            vocab = int(raw.get("vocab_size", max(int(x) for x in ids) + 1))
        elif isinstance(raw, Mapping):
            pairs = sorted((int(key), int(value)) for key, value in raw.items())
            if [key for key, _ in pairs] != list(range(256)):
                raise ValueError(
                    "tokenizer mapping must be 256 entries keyed by byte 0..255, "
                    f"got {len(pairs)} entries"
                )
            ids = [value for _, value in pairs]
            vocab = max(ids) + 1
        else:
            ids = raw
            vocab = max(int(x) for x in ids) + 1
        ids = [int(x) for x in ids]
        if len(ids) != 256:
            raise ValueError(f"tokenizer mapping must have 256 entries, got {len(ids)}")
        if any(not 0 <= x for x in ids):
            raise ValueError("tokenizer ids must be >= 0")
        return cls(
            byte_to_id=tuple(ids),
            vocab_size=vocab,
            path=str(path),
            sha256=file_sha256(path),
        )

    def encode(self, text: str) -> list[int]:
        return [self.byte_to_id[b] for b in str(text).encode("utf-8")]

    def provenance(self) -> dict:
        return {
            "kind": "byte-map",
            "path": self.path,
            "sha256": self.sha256,
            "vocab_size": int(self.vocab_size),
        }


# ---------------------------------------------------------------------------
# real-core tokenizers: an HF tokenizer.json (byte-level BPE) or a byte map
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte <-> unicode table: every byte becomes a printable char."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points = byte_values[:]
    next_point = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            code_points.append(256 + next_point)
            next_point += 1
    return dict(zip(byte_values, (chr(point) for point in code_points)))


BYTES_TO_UNICODE: dict[int, str] = _bytes_to_unicode()
UNICODE_TO_BYTES: dict[str, int] = {char: byte for byte, char in BYTES_TO_UNICODE.items()}
#: Unicode White_Space beyond category Zs (Python's str.isspace is broader).
_WHITESPACE_EXTRA = frozenset("\t\n\v\f\r\x85\u2028\u2029")
_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")


def _is_space(char: str) -> bool:
    return char in _WHITESPACE_EXTRA or unicodedata.category(char) == "Zs"


def _char_class(char: str) -> str:
    """space / letter / number / other - exactly the GPT-2 pattern's classes."""
    if _is_space(char):
        return "space"
    category = unicodedata.category(char)
    if category.startswith("L"):
        return "letter"
    if category.startswith("N"):
        return "number"
    return "other"


def _gpt2_match_len(text: str, start: int) -> int:
    """Length of the GPT-2 regex match at ``start`` (ordered alternatives)."""
    n = len(text)
    char = text[start]
    if char == "'":
        for suffix in _CONTRACTIONS:
            if text.startswith(suffix, start + 1):
                return 1 + len(suffix)
    if char == " " and start + 1 < n and not _is_space(text[start + 1]):
        pos = start + 1
        kind = _char_class(text[pos])
        while pos < n and _char_class(text[pos]) == kind:
            pos += 1
        return pos - start
    if not _is_space(char):
        kind = _char_class(char)
        pos = start
        while pos < n and _char_class(text[pos]) == kind:
            pos += 1
        return pos - start
    pos = start
    while pos < n and _is_space(text[pos]):
        pos += 1
    if pos == n:
        return pos - start
    return max(1, pos - 1 - start)


def gpt2_split(text: str) -> list[str]:
    """The GPT-2 pre-tokenization regex as a hand-written scanner."""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        length = _gpt2_match_len(text, start)
        pieces.append(text[start:start + length])
        start += length
    return pieces


def _split_digits(text: str, individual_digits: bool) -> list[str]:
    """HF ``Digits`` pre-tokenizer: digit spans split off from the rest."""
    pieces: list[str] = []
    buffer = ""
    for char in text:
        if char.isnumeric():
            if buffer:
                pieces.append(buffer)
                buffer = ""
            if individual_digits:
                pieces.append(char)
            elif pieces and pieces[-1].isnumeric():
                pieces[-1] += char
            else:
                pieces.append(char)
        else:
            buffer += char
    if buffer:
        pieces.append(buffer)
    return pieces


class HfBpeTokenizer:
    """Self-contained HF ``tokenizer.json`` byte-level BPE encoder.

    Reproduces ``tokenizers.Tokenizer.from_file(path).encode(text).ids`` for
    byte-level BPE models (GPT-2 style): ByteLevel/Digits pre-tokenization, BPE
    merges ranked by their position in the merges list, added-token extraction
    and ByteLevel decoding. Unsupported components (a normalizer, a
    post-processor, byte fallback, ...) raise instead of encoding differently.
    """

    def __init__(
        self,
        *,
        vocab: Mapping[str, int],
        merges: Mapping[tuple[str, str], int],
        added_tokens: Mapping[str, int],
        pre_steps: Sequence[tuple[str, bool]],
        byte_level_decoder: bool,
        unk_id: int | None = None,
        path: str | None = None,
        sha256: str | None = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.merges = dict(merges)
        self.added_tokens = dict(added_tokens)
        self._added_by_length = tuple(
            sorted(self.added_tokens, key=lambda token: (-len(token), token))
        )
        self._pre_steps = tuple(pre_steps)
        self.byte_level_decoder = bool(byte_level_decoder)
        self.unk_id = unk_id
        self.path = path
        self.sha256 = sha256
        self.id_to_token: dict[int, str] = {
            int(token_id): token for token, token_id in self.vocab.items()
        }
        for token, token_id in self.added_tokens.items():
            self.id_to_token.setdefault(int(token_id), token)
        self._added_ids = frozenset(int(i) for i in self.added_tokens.values())
        self.vocab_size = max(self.id_to_token) + 1
        self.name = "hf-bpe"

    # -- construction -------------------------------------------------------
    @classmethod
    def from_json(cls, path: str | Path) -> "HfBpeTokenizer":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, path=str(path), sha256=file_sha256(path))

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        path: str | None = None,
        sha256: str | None = None,
    ) -> "HfBpeTokenizer":
        for key in ("normalizer", "post_processor"):
            if raw.get(key) is not None:
                raise ValueError(
                    f"self-contained BPE encoder: a {key} is not supported; "
                    "install the `tokenizers` package to load this file"
                )
        model = raw.get("model")
        if not isinstance(model, Mapping) or model.get("type") != "BPE":
            kind = model.get("type") if isinstance(model, Mapping) else None
            raise ValueError(
                f"self-contained BPE encoder: model type {kind!r} is not 'BPE'"
            )
        unsupported = {
            key: model.get(key)
            for key in (
                "byte_fallback",
                "fuse_unk",
                "ignore_merges",
                "continuing_subword_prefix",
                "end_of_word_suffix",
            )
            if model.get(key)
        }
        if unsupported:
            raise ValueError(
                "self-contained BPE encoder: unsupported BPE options "
                f"{sorted(unsupported)}; install the `tokenizers` package"
            )
        vocab = {
            str(token): int(token_id)
            for token, token_id in (model.get("vocab") or {}).items()
        }
        if not vocab:
            raise ValueError("tokenizer.json has an empty BPE vocab")
        merges: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(model.get("merges") or []):
            if isinstance(entry, str):
                left, _, right = entry.partition(" ")
            elif isinstance(entry, Sequence) and len(entry) == 2:
                left, right = str(entry[0]), str(entry[1])
            else:
                raise ValueError(f"unsupported merge entry {entry!r}")
            merges[(left, right)] = rank
        added = {
            str(spec["content"]): int(spec["id"])
            for spec in raw.get("added_tokens") or []
        }
        pre_steps: list[tuple[str, bool]] = []
        pre = raw.get("pre_tokenizer")
        if pre is not None:
            parts = (
                pre.get("pretokenizers", [])
                if pre.get("type") == "Sequence"
                else [pre]
            )
            for part in parts:
                if part.get("type") == "Digits":
                    pre_steps.append(
                        ("digits", bool(part.get("individual_digits", False)))
                    )
                elif part.get("type") == "ByteLevel":
                    pre_steps.append(
                        ("byte_level", bool(part.get("use_regex", True)))
                    )
                else:
                    raise ValueError(
                        "self-contained BPE encoder: pre_tokenizer "
                        f"{part.get('type')!r} is not supported"
                    )
        decoder = raw.get("decoder")
        unk_token = model.get("unk_token")
        unk_id = None
        if unk_token is not None:
            unk_id = vocab.get(unk_token, added.get(unk_token))
        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added,
            pre_steps=pre_steps,
            byte_level_decoder=bool(decoder and decoder.get("type") == "ByteLevel"),
            unk_id=unk_id,
            path=path,
            sha256=sha256,
        )

    # -- encoding -----------------------------------------------------------
    def _pretokenize(self, text: str) -> list[str]:
        splits = [text]
        for kind, flag in self._pre_steps:
            if kind == "digits":
                splits = [
                    piece for split in splits
                    for piece in _split_digits(split, flag)
                ]
                continue
            mapped: list[str] = []  # byte_level
            for split in splits:
                pieces = gpt2_split(split) if flag else [split]
                mapped.extend(
                    "".join(BYTES_TO_UNICODE[byte] for byte in piece.encode("utf-8"))
                    for piece in pieces
                )
            splits = mapped
        return splits

    def _bpe(self, word: str) -> list[str]:
        """Greedy BPE: merge the lowest-rank pair, leftmost on ties (HF order)."""
        symbols = list(word)
        while len(symbols) > 1:
            best_rank = None
            best_pos = -1
            for pos in range(len(symbols) - 1):
                rank = self.merges.get((symbols[pos], symbols[pos + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pos = rank, pos
            if best_rank is None:
                break
            symbols[best_pos:best_pos + 2] = [
                symbols[best_pos] + symbols[best_pos + 1]
            ]
        return symbols

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._pretokenize(text):
            for token in self._bpe(piece):
                token_id = self.vocab.get(token)
                if token_id is not None:
                    ids.append(token_id)
                elif self.unk_id is not None:
                    ids.append(self.unk_id)
                # no unk: the reference tokenizers BPE drops the symbol; mirror it
        return ids

    def _added_match(self, text: str, start: int) -> str | None:
        for candidate in self._added_by_length:
            if text.startswith(candidate, start):
                return candidate
        return None

    def encode(self, text: str) -> list[int]:
        text = str(text)
        ids: list[int] = []
        plain_start = 0
        pos = 0
        while pos < len(text):
            hit = self._added_match(text, pos)
            if hit is None:
                pos += 1
                continue
            if plain_start < pos:
                ids.extend(self._encode_ordinary(text[plain_start:pos]))
            ids.append(self.added_tokens[hit])
            pos += len(hit)
            plain_start = pos
        if plain_start < len(text):
            ids.extend(self._encode_ordinary(text[plain_start:]))
        return ids

    # -- decoding -----------------------------------------------------------
    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        run: list[str] = []

        def flush() -> None:
            if not run:
                return
            text = "".join(run)
            if self.byte_level_decoder:
                raw = bytes(UNICODE_TO_BYTES[char] for char in text)
                out.append(raw.decode("utf-8", errors="replace"))
            else:
                out.append(text)
            run.clear()

        for token_id in ids:
            token_id = int(token_id)
            token = self.id_to_token.get(token_id)
            if token is None:
                raise ValueError(f"unknown token id {token_id}")
            if token_id in self._added_ids:
                flush()
                out.append(token)
            else:
                run.append(token)
        flush()
        return "".join(out)

    # -- provenance ---------------------------------------------------------
    def provenance(self) -> dict:
        return {
            "kind": "hf-bpe",
            "path": self.path,
            "sha256": self.sha256,
            "vocab_size": int(self.vocab_size),
            "backend": "self-contained-bpe",
        }


class NativeHfTokenizer:
    """The installed ``tokenizers`` backend for an HF tokenizer.json."""

    def __init__(self, native, *, path: str | None = None, sha256: str | None = None):
        self.native = native
        self.path = path
        self.sha256 = sha256
        self.vocab_size = int(native.get_vocab_size())
        self.name = "hf-bpe"

    def encode(self, text: str) -> list[int]:
        return [int(token_id) for token_id in self.native.encode(str(text)).ids]

    def decode(self, ids: Sequence[int]) -> str:
        return self.native.decode([int(i) for i in ids], skip_special_tokens=False)

    def provenance(self) -> dict:
        return {
            "kind": "hf-bpe",
            "path": self.path,
            "sha256": self.sha256,
            "vocab_size": int(self.vocab_size),
            "backend": "tokenizers",
        }


def is_hf_tokenizer_json(raw: Any) -> bool:
    """True for a full HF tokenizer.json (not a flat byte -> id map)."""
    return (
        isinstance(raw, Mapping)
        and "model" in raw
        and ("added_tokens" in raw or "pre_tokenizer" in raw)
    )


def _import_tokenizers():
    """The ``tokenizers`` package when importable in this environment, else None."""
    try:
        import tokenizers  # noqa: F401
    except Exception:  # pragma: no cover - depends on the environment
        return None
    return tokenizers


def load_tokenizer(path: str | Path, *, prefer_native: bool = True):
    """Load a real-core tokenizer, detecting the file kind.

    * a full HF ``tokenizer.json`` (BPE) -> the installed ``tokenizers`` package
      when importable, else :class:`HfBpeTokenizer` (self-contained);
    * a flat 256-entry byte -> id mapping -> :class:`ByteMappingTokenizer`.
    """
    path = Path(path).expanduser()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if is_hf_tokenizer_json(raw):
        sha256 = file_sha256(path)
        tokenizers = _import_tokenizers() if prefer_native else None
        if tokenizers is not None:
            native = tokenizers.Tokenizer.from_file(str(path))
            return NativeHfTokenizer(native, path=str(path), sha256=sha256)
        return HfBpeTokenizer.from_dict(raw, path=str(path), sha256=sha256)
    if isinstance(raw, Mapping) and "model" in raw:
        raise ValueError(
            f"{path}: not a recognizable HF tokenizer.json (needs 'model' and "
            "'added_tokens'/'pre_tokenizer')"
        )
    return ByteMappingTokenizer.from_json(path)


def tokenizer_provenance(tokenizer: Any) -> dict:
    """Provenance recorded in the run card: kind, path, sha256, vocab size."""
    method = getattr(tokenizer, "provenance", None)
    if callable(method):
        return dict(method())
    return {
        "kind": type(tokenizer).__name__,
        "path": None,
        "sha256": None,
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0)),
    }


@dataclass
class CoreBundle:
    """A core model plus the tokenizer that feeds it and where it came from."""

    core: Any
    tokenizer: Any
    name: str
    vocab_size: int
    source: str  # "fake" | "real"

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tokenizer.encode(text)]


@dataclass(frozen=True)
class CoreSpec:
    """Which core to build: the constructed dry-run core or the real loader."""

    kind: str = "fake"
    model_dir: str | None = None
    tokenizer_json: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("fake", "real"):
            raise ValueError(f"core kind must be 'fake' or 'real', got {self.kind!r}")


def make_fake_bundle(seed: int = 0) -> CoreBundle:
    """The dry-run core: a tiny PretrainedCore CONSTRUCTED from a config.

    No checkpoint is read, no weights are downloaded, and the real SmolLM2
    path is never touched. The base is frozen at construction (PretrainedCore).
    """
    _require_torch("make_fake_bundle")
    config = pretrained.PretrainedConfig.from_dict(FAKE_CORE_CONFIG)
    _seed_torch("fake-core", int(seed))
    core = pretrained.PretrainedCore(config)
    # Calibrate the random logits: a freshly initialized tiny core is wildly
    # overconfident (CE ~30 nats/token), which would make every headroom gap
    # trivial. Scaling the tied embedding/lm_head down brings the base CE to
    # ~ln(vocab). Dry-run only - never applied to a loaded checkpoint.
    with torch.no_grad():
        core.model.embed_tokens.weight.mul_(0.1)
    return CoreBundle(
        core=core,
        tokenizer=ByteTokenizer(config.vocab_size),
        name="fake:tiny-llama",
        vocab_size=config.vocab_size,
        source="fake",
    )


def make_core_bundle(spec: CoreSpec, seed: int = 0) -> CoreBundle:
    """Build the core named by ``spec``.

    ``fake`` never touches disk. ``real`` loads the local checkpoint through
    :meth:`PretrainedCore.from_pretrained` - selectable, but the tests patch
    that method to raise and assert it is never called.
    """
    if spec.kind == "fake":
        return make_fake_bundle(seed)
    if not spec.model_dir:
        raise ValueError(
            "real core: --model-dir is required (a local HF-style checkpoint; "
            "nothing is ever downloaded)"
        )
    if pretrained.PretrainedCore is None:  # pragma: no cover - needs torch
        raise RuntimeError("real core needs torch; set TMT_TORCH_SITE")
    tokenizer = (
        load_tokenizer(spec.tokenizer_json)
        if spec.tokenizer_json
        else ByteTokenizer(256)
    )
    core = pretrained.PretrainedCore.from_pretrained(spec.model_dir)
    if int(tokenizer.vocab_size) != int(core.config.vocab_size):
        raise ValueError(
            f"tokenizer vocab ({tokenizer.vocab_size}) != core vocab "
            f"({core.config.vocab_size}): pass --tokenizer-json with the "
            "checkpoint's own tokenizer.json"
        )
    return CoreBundle(
        core=core,
        tokenizer=tokenizer,
        name=f"real:{Path(spec.model_dir).expanduser().name}",
        vocab_size=core.config.vocab_size,
        source="real",
    )


def select_embedder(name: str = DEFAULT_EMBEDDER_NAME):
    """The store-addressing embedder: the plumbing stand-in or the D2 MiniLM."""
    if name == "hashing":
        return HashingEmbedder()
    if name == "minilm":  # pragma: no cover - needs the locked MiniLM weights
        from tmt3.store.minilm import MinilmEmbedder

        return MinilmEmbedder()
    raise ValueError(f"unknown embedder {name!r}; expected 'hashing' or 'minilm'")


# ---------------------------------------------------------------------------
# domains
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DomainSpec:
    """One Track-4M stream domain plus its recorded contamination risk."""

    name: str
    source: str
    contamination_risk: str


DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec(
        name="synthetic",
        source="tmt3.data.synthetic.generate_stream",
        contamination_risk=(
            "none: facts are generated (alphabet-16 payloads); nothing is sampled "
            "from any corpus"
        ),
    ),
    DomainSpec(
        name="repo_docs",
        source="docs/*.md",
        contamination_risk=(
            "zero: niche repository text; a pretrained core is very unlikely to "
            "have seen it"
        ),
    ),
    DomainSpec(
        name="wave2_sample",
        source="data/wave2_sample",
        contamination_risk=(
            "HIGH: public-domain books (Alice, Moby Dick, ...) are almost certainly "
            "in unknown pretraining corpora; headroom there may be contamination-"
            "inflated and is NOT claimed clean"
        ),
    ),
)
DOMAIN_BY_NAME: dict[str, DomainSpec] = {spec.name: spec for spec in DOMAIN_SPECS}
DOMAIN_NAMES: tuple[str, ...] = tuple(spec.name for spec in DOMAIN_SPECS)


@dataclass
class DomainData:
    """One domain's text splits (train/eval) plus the wake stream when any."""

    name: str
    train_text: str
    eval_text: str
    spec: DomainSpec
    stream: list | None = None


def _read_text(paths: Iterable[Path], max_bytes: int) -> str:
    parts: list[str] = []
    used = 0
    for path in paths:
        if used >= max_bytes:
            break
        raw = path.read_bytes()[: max_bytes - used]
        used += len(raw)
        parts.append(raw.decode("utf-8", errors="replace"))
    return "".join(parts)


def _split_text(text: str) -> tuple[str, str]:
    halfway = max(1, len(text) // 2)
    return text[:halfway], text[halfway:]


def load_domain(
    name: str, *, seed: int = 0, max_bytes: int = 2048,
    synthetic_steps: int = 24, repo_root: Path = REPO_ROOT,
) -> DomainData:
    """Deterministic train/eval text (and wake stream) for one domain.

    Bounded by ``max_bytes`` so a dry run is small; the real path can raise it.
    """
    if name not in DOMAIN_BY_NAME:
        raise KeyError(f"unknown domain {name!r}; known domains: {DOMAIN_NAMES}")
    spec = DOMAIN_BY_NAME[name]
    if name == "synthetic":
        stream = generate_stream(
            seed=int(seed) * 100 + DOMAIN_NAMES.index(name),
            n_steps=int(synthetic_steps),
            probe_rate=0.1,
            distractor_rate=0.3,
        )
        # Train/eval text excludes probes AND recall-query text: probe text must
        # never be parametric training data either (the wake stream keeps them
        # typed, so the quarantine sees them).
        clean = [
            item.text for item in stream
            if item.kind != "query" and not (item.kind == "fact" and item.is_probe)
        ]
        text = "\n".join(clean)
        train, eval_ = _split_text(text)
        return DomainData(name, train, eval_, spec, stream=stream)
    if name == "repo_docs":
        paths = sorted((repo_root / "docs").glob("*.md"))
        text = _read_text(paths, max_bytes)
    else:  # wave2_sample
        paths = sorted((repo_root / "data" / "wave2_sample").glob("*.txt"))
        text = _read_text(paths, max_bytes)
    if not text:
        raise FileNotFoundError(f"domain {name!r}: no source text found under {repo_root}")
    train, eval_ = _split_text(text)
    return DomainData(name, train, eval_, spec)


def load_domains(
    names: Sequence[str] = DOMAIN_NAMES, *, seed: int = 0, max_bytes: int = 2048,
    synthetic_steps: int = 24, repo_root: Path = REPO_ROOT,
) -> dict[str, DomainData]:
    return {
        name: load_domain(
            name, seed=seed, max_bytes=max_bytes, synthetic_steps=synthetic_steps,
            repo_root=repo_root,
        )
        for name in names
    }


# ---------------------------------------------------------------------------
# life items (one step of a wake stream)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LifeItem:
    """One wake step: a storable observation, a probe, or a recall query."""

    domain: str
    step: int
    text: str
    kind: str  # "fact" | "chunk" | "probe" | "query"
    fact_id: str | None = None
    is_probe: bool = False
    gold_text: str | None = None


def text_items(domain: str, text: str, chunk_chars: int = 256) -> list[LifeItem]:
    """Split a domain text into storable chunk items."""
    chunks = [text[i: i + chunk_chars] for i in range(0, len(text), chunk_chars)]
    return [
        LifeItem(domain=domain, step=i, text=chunk, kind="chunk")
        for i, chunk in enumerate(chunks) if chunk.strip()
    ]


def stream_items(domain: str, stream: Sequence) -> list[LifeItem]:
    """Synthetic StreamItems -> LifeItems (probes and queries stay typed)."""
    items: list[LifeItem] = []
    for item in stream:
        if item.kind == "fact":
            kind = "probe" if item.is_probe else "fact"
            items.append(
                LifeItem(domain=domain, step=item.step, text=item.text, kind=kind,
                         fact_id=item.fact_id, is_probe=bool(item.is_probe))
            )
        elif item.kind == "query":
            items.append(
                LifeItem(domain=domain, step=item.step, text=item.text, kind="query",
                         fact_id=item.fact_id)
            )
        else:
            items.append(LifeItem(domain=domain, step=item.step, text=item.text,
                                  kind="chunk"))
    return items


def life_items(domain_data: Mapping[str, DomainData], order: Sequence[str],
               chunk_chars: int = 256) -> list[LifeItem]:
    """The ordered wake stream of a life: each domain's items, in order."""
    items: list[LifeItem] = []
    for domain in order:
        data = domain_data[domain]
        if data.stream is not None:
            items.extend(stream_items(domain, data.stream))
        else:
            items.extend(text_items(domain, data.train_text, chunk_chars))
    return items


# ---------------------------------------------------------------------------
# probe quarantine (structural)
# ---------------------------------------------------------------------------
class QuarantineViolation(RuntimeError):
    """Probe / recall-query text tried to enter the store or surprise buffer."""


@dataclass
class QuarantineGuard:
    """Text-level quarantine: probe and query text can never be written.

    :meth:`quarantine` registers text; :meth:`check` raises
    :class:`QuarantineViolation` if a write contains registered text (or is
    contained in it, for fragments). Registration happens BEFORE a stream is
    consumed, so order inside the stream cannot hide a leak.
    """

    quarantined: list[str] = field(default_factory=list)
    violations: int = 0
    checks: int = 0

    def quarantine(self, text: str) -> None:
        text = str(text).strip()
        if text and text not in self.quarantined:
            self.quarantined.append(text)

    def contains_quarantined(self, text: str) -> str | None:
        """The first registered text that overlaps ``text``, else None."""
        text = str(text)
        stripped = text.strip()
        for probe in self.quarantined:
            if probe in text or (stripped and stripped in probe):
                return probe
        return None

    def check(self, text: str, where: str = "write") -> None:
        self.checks += 1
        hit = self.contains_quarantined(text)
        if hit is not None:
            self.violations += 1
            raise QuarantineViolation(
                f"{where}: text {str(text)[:60]!r} overlaps quarantined probe/query "
                f"text {hit[:60]!r}; probes never enter the store or surprise buffer"
            )

    def to_dict(self) -> dict:
        return {
            "quarantined_texts": len(self.quarantined),
            "checks": self.checks,
            "violations": self.violations,
        }


def audit_quarantine(
    guard: QuarantineGuard, store: SlotStore, surprise: SurpriseBuffer
) -> dict:
    """Post-run audit: any registered text in the store or the surprise buffer?"""
    payloads = [text for _, text in store.iter_payloads(retrievable_only=False)]
    store_leaks = [
        text for text in payloads if guard.contains_quarantined(text) is not None
    ]
    surprise_leaks = []
    for slot_id, _score in surprise.items():
        record = store.get_record(slot_id)
        if guard.contains_quarantined(record.payload_raw_text) is not None:
            surprise_leaks.append(slot_id)
    return {
        "store_slots": len(store),
        "surprise_entries": len(surprise),
        "store_leaks": len(store_leaks),
        "surprise_leaks": len(surprise_leaks),
        "clean": not store_leaks and not surprise_leaks,
    }


# ---------------------------------------------------------------------------
# token budget (one per life, evals included)
# ---------------------------------------------------------------------------
class TokenBudgetExceeded(RuntimeError):
    """A life asked for more tokens than its cap allows."""


@dataclass
class TokenBudget:
    """Accumulates every forward pass's tokens and refuses to exceed ``cap``.

    The cap is hard: it can never exceed :data:`TOKEN_CAP_PER_LIFE` (§8 Phase 4).
    ``entries`` is the spend ledger recorded in the run card.
    """

    cap: int = TOKEN_CAP_PER_LIFE
    spent: int = 0
    entries: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        cap = int(self.cap)
        if cap < 1:
            raise ValueError(f"token cap must be >= 1, got {cap}")
        if cap > TOKEN_CAP_PER_LIFE:
            raise ValueError(
                f"token cap {cap:,} exceeds the hard §8 Phase 4 limit of "
                f"{TOKEN_CAP_PER_LIFE:,} tokens per life (evals included)"
            )
        self.cap = cap

    @property
    def remaining(self) -> int:
        return self.cap - self.spent

    def spend(self, n: int, what: str = "forward") -> int:
        """Charge ``n`` tokens to the life; raise before any overrun."""
        n = int(n)
        if n < 0:
            raise ValueError(f"cannot spend a negative token count: {n}")
        if self.spent + n > self.cap:
            raise TokenBudgetExceeded(
                f"life token cap exceeded at {what!r}: {self.spent:,} + {n:,} > "
                f"{self.cap:,} (evals are inside the cap)"
            )
        self.spent += n
        self.entries.append({"what": what, "tokens": n, "spent": self.spent})
        return self.spent

    def ledger(self, top: int = 8) -> dict:
        """Compact spend record: total plus the largest entries."""
        by_what: dict[str, int] = {}
        for entry in self.entries:
            by_what[entry["what"]] = by_what.get(entry["what"], 0) + entry["tokens"]
        largest = sorted(by_what.items(), key=lambda pair: (-pair[1], pair[0]))[:top]
        return {
            "cap": self.cap,
            "spent": self.spent,
            "remaining": self.remaining,
            "n_forwards": len(self.entries),
            "by_activity": {name: tokens for name, tokens in largest},
        }


# ---------------------------------------------------------------------------
# wake: stream -> store + surprise buffer, with quarantine enforced
# ---------------------------------------------------------------------------
def _mean_ce(core, ids: Sequence[int], budget: TokenBudget | None,
             what: str = "forward") -> float:
    """Mean next-token CE of ``ids`` under ``core`` (read-only, no grad)."""
    _require_torch("_mean_ce")
    ids = [int(i) for i in ids]
    if len(ids) < 2:
        raise ValueError(f"{what}: need at least 2 token ids, got {len(ids)}")
    if budget is not None:
        budget.spend(len(ids) - 1, what)
    with torch.no_grad():
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        logits = core(x)
        target = torch.tensor(ids[1:], dtype=torch.long)
        return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target))


def _split_payload(text: str) -> list[str]:
    """Split text into pieces of at most MAX_PAYLOAD_TOKENS core tokens."""
    if count_core_tokens(text) <= MAX_PAYLOAD_TOKENS:
        return [text]
    pieces: list[str] = []
    rest = text
    while rest:
        lo, hi = 1, len(rest)
        while lo < hi:  # largest prefix within the cap
            mid = (lo + hi + 1) // 2
            if count_core_tokens(rest[:mid]) <= MAX_PAYLOAD_TOKENS:
                lo = mid
            else:
                hi = mid - 1
        pieces.append(rest[:lo])
        rest = rest[lo:]
    return pieces


@dataclass
class WakeState:
    """Everything one wake pass produced."""

    store: SlotStore
    surprise: SurpriseBuffer
    guard: QuarantineGuard
    written: int = 0
    quarantined: int = 0
    tokens: int = 0

    def audit(self) -> dict:
        return audit_quarantine(self.guard, self.store, self.surprise)


def new_wake(max_slots: int = 200_000, surprise_capacity: int = 10_000,
             key_dim: int = 384) -> WakeState:
    store = SlotStore(max_slots=max_slots, key_dim=key_dim)
    surprise = SurpriseBuffer(capacity=surprise_capacity, store=store)
    return WakeState(store=store, surprise=surprise, guard=QuarantineGuard())


def wake_step(
    item: LifeItem,
    wake: WakeState,
    core,
    tokenizer,
    embedder,
    stream_hash: str,
    budget: TokenBudget,
) -> list[int]:
    """Store one observation (split into <=64-token slots) and rank it.

    Refuses probe/query items outright and re-checks the quarantine guard on
    every write: a violation raises before the store or buffer is touched.
    """
    if item.is_probe or item.kind in PROBE_KINDS:
        raise QuarantineViolation(
            f"wake: {item.kind} item {item.text[:60]!r} must never be written to the "
            "store or the surprise buffer"
        )
    wake.guard.check(item.text, where=f"wake:{item.domain}")
    ids = [int(i) for i in tokenizer.encode(item.text)]
    if len(ids) < 2:
        return []
    score = _mean_ce(core, ids, budget, what="wake_surprise")
    wake.tokens += len(ids) - 1
    slot_ids: list[int] = []
    for chunk_idx, piece in enumerate(_split_payload(item.text)):
        wake.guard.check(piece, where=f"slot:{item.domain}")
        record = SlotRecord(
            slot_id=wake.store.high_water_mark + 1,
            episode_id=f"{item.domain}-{item.step}",
            chunk_idx=chunk_idx,
            key_vector=embedder.encode(piece),
            payload_raw_text=piece,
            provenance={
                "source": item.domain,
                "stream_hash": stream_hash,
                "step": int(item.step),
                "fact_id": item.fact_id,
                "kind": item.kind,
            },
            trust_tier="T1",
            role="external",
            created_at_step=int(item.step),
            encoder_version_hash=str(embedder.encoder_version_hash),
            status="active",
        )
        slot_id = wake.store.append(record)
        wake.surprise.add(slot_id, score)
        slot_ids.append(slot_id)
        wake.written += 1
    return slot_ids


def run_wake(
    items: Sequence[LifeItem],
    wake: WakeState,
    core,
    tokenizer,
    embedder,
    stream_hash: str,
    budget: TokenBudget,
) -> WakeState:
    """Consume a life stream: probes and queries are quarantined, never stored."""
    for item in items:
        if item.kind in PROBE_KINDS or item.is_probe:
            wake.guard.quarantine(item.text)
    for item in items:
        if item.kind in PROBE_KINDS or item.is_probe:
            wake.quarantined += 1
            continue
        wake_step(item, wake, core, tokenizer, embedder, stream_hash, budget)
    return wake


# ---------------------------------------------------------------------------
# runner configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunnerConfig:
    """One runner configuration; its canonical JSON hash goes into the run card."""

    domain_names: tuple[str, ...] = DOMAIN_NAMES
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    k_experts: int | None = None  # None -> number of kept domains
    token_cap: int = TOKEN_CAP_PER_LIFE
    seq_len: int = 24
    steps_per_domain: int = 2
    replay_per_domain: int = 1
    eval_blocks: int = 2
    max_domain_bytes: int = 2048
    synthetic_steps: int = 24
    #: Headroom-gate optimizer steps PER DOMAIN (not a round-robin total).
    headroom_steps_per_domain: int = 4
    lr: float = 1e-2
    retrieval_arm: str = "dense"
    retrieval_k: int = 2
    context_token_cap: int = 48
    margin_se: float = HEADROOM_MARGIN_SE
    embedder: str = "hashing"

    def __post_init__(self) -> None:
        if not self.domain_names:
            raise ValueError("at least one domain is required")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError(f"seeds must be a non-empty unique list, got {self.seeds}")
        if self.k_experts is not None and int(self.k_experts) < 1:
            raise ValueError(f"k_experts must be >= 1, got {self.k_experts}")
        if not 1 <= int(self.token_cap) <= TOKEN_CAP_PER_LIFE:
            raise ValueError(
                f"token_cap must be in [1, {TOKEN_CAP_PER_LIFE}], got {self.token_cap}"
            )
        if int(self.seq_len) < 4:
            raise ValueError(f"seq_len must be >= 4, got {self.seq_len}")
        if int(self.steps_per_domain) < 0:
            raise ValueError(f"steps_per_domain must be >= 0, got {self.steps_per_domain}")
        if int(self.headroom_steps_per_domain) < 0:
            raise ValueError(
                "headroom_steps_per_domain must be >= 0, got "
                f"{self.headroom_steps_per_domain}"
            )

    def to_dict(self) -> dict:
        return {
            "domain_names": list(self.domain_names),
            "seeds": list(self.seeds),
            "k_experts": self.k_experts,
            "token_cap": int(self.token_cap),
            "seq_len": int(self.seq_len),
            "steps_per_domain": int(self.steps_per_domain),
            "replay_per_domain": int(self.replay_per_domain),
            "eval_blocks": int(self.eval_blocks),
            "max_domain_bytes": int(self.max_domain_bytes),
            "synthetic_steps": int(self.synthetic_steps),
            "headroom_steps_per_domain": int(self.headroom_steps_per_domain),
            "lr": float(self.lr),
            "retrieval_arm": self.retrieval_arm,
            "retrieval_k": int(self.retrieval_k),
            "context_token_cap": int(self.context_token_cap),
            "margin_se": float(self.margin_se),
            "embedder": self.embedder,
        }

    def hash(self) -> str:
        """Canonical content hash (feeds the run card's config_hash)."""
        return hash_payload(self.to_dict())


#: Gate/dry-run configuration: tiny everywhere, the whole schedule in seconds.
#: ``headroom_steps_per_domain=8`` = the old 24 round-robin steps over the dry
#: run's 3 domains, so every dry-run domain keeps a clear headroom margin
#: (12/domain overfits the tiny core and drops synthetic).
DRY_RUN_CONFIG = RunnerConfig(headroom_steps_per_domain=8)


# ---------------------------------------------------------------------------
# text -> chunks -> token ids
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_chars: int = 256) -> list[str]:
    """Split text into bounded character chunks (a chunk is one training unit)."""
    chunks = [text[i: i + chunk_chars] for i in range(0, len(text), chunk_chars)]
    return [chunk for chunk in chunks if chunk.strip()]


def chunk_pairs(
    tokenizer, text: str, seq_len: int, chunk_chars: int = 256
) -> list[tuple[str, list[int]]]:
    """(chunk text, token ids) pairs: text feeds retrieval queries, ids the CE."""
    out: list[tuple[str, list[int]]] = []
    for chunk in chunk_text(text, chunk_chars):
        ids = [int(i) for i in tokenizer.encode(chunk)][: int(seq_len)]
        if len(ids) >= 2:
            out.append((chunk, ids))
    return out


def _domain_chunks(
    data: DomainData, split: str, seq_len: int, tokenizer
) -> list[tuple[str, list[int]]]:
    text = data.train_text if split == "train" else data.eval_text
    return chunk_pairs(tokenizer, text, seq_len)


# ---------------------------------------------------------------------------
# training helpers (one forward/backward, budgeted)
# ---------------------------------------------------------------------------
def _sequence_tensors(prefix: Sequence[int], ids: Sequence[int]):
    """(x, y, prefix_len): x predicts y; y is exactly the target ids."""
    ids = [int(i) for i in ids]
    prefix = [int(i) for i in prefix]
    if len(ids) < 2:
        raise ValueError(f"need at least 2 target ids, got {len(ids)}")
    if not prefix:
        return torch.tensor([ids[:-1]], dtype=torch.long), torch.tensor(ids[1:]), 0
    full = prefix + ids
    return torch.tensor([full[:-1]], dtype=torch.long), torch.tensor(ids), len(prefix)


def _select_logits(logits, prefix_len: int, n_targets: int):
    out = logits[:, prefix_len - 1:] if prefix_len else logits
    if out.shape[1] != n_targets:
        raise AssertionError(
            f"logit selection gave {out.shape[1]} positions for {n_targets} targets"
        )
    return out


def _ce_forward(core, prefix, ids, budget: TokenBudget, what: str):
    """CE loss tensor (grad tracked) for one (prefix, target) sequence."""
    x, y, prefix_len = _sequence_tensors(prefix, ids)
    budget.spend(x.shape[1], what)
    logits = core(x)
    selected = _select_logits(logits, prefix_len, y.shape[0])
    return F.cross_entropy(selected.reshape(-1, selected.shape[-1]), y)


def _eval_ce(core, prefix, ids, budget: TokenBudget, what: str = "eval_ce") -> float:
    """Read-only CE of one (prefix, target) sequence."""
    with torch.no_grad():
        return float(_ce_forward(core, prefix, ids, budget, what))


# ---------------------------------------------------------------------------
# arm runtimes: adapters (single LoRA or K routed experts) on a core clone
# ---------------------------------------------------------------------------
@dataclass
class ArmRuntime:
    """One arm's trainable state on its own core clone."""

    arm: str
    spec: ArmSpec
    core: Any
    params: list
    optimizer: Any
    banks: dict[str, Any]
    n_trainable: int
    rank: int

    @property
    def per_expert(self) -> int | None:
        if not self.banks:
            return None
        return int(sum(bank.per_expert_count() for bank in self.banks.values()))


def build_arm_runtime(
    bundle: CoreBundle, arm: str, *, k_experts: int, lr: float, seed: int
) -> ArmRuntime:
    """Clone the core and install exactly this arm's trainable capacity.

    * single LoRA arms: :func:`attach_lora` at the arm's rank (16, or 16 x K for
      the parameter-matched (iv') and the joint upper bound);
    * (v): K :class:`RoutedLoRAExperts` banks, rank 16 each - total trainable
      params equal (iv')'s by construction;
    * (ii) store-only: nothing trainable.
    """
    _require_torch("build_arm_runtime")
    spec = arm_spec(arm)
    if int(k_experts) < 1:
        raise ValueError(f"k_experts must be >= 1, got {k_experts}")
    _seed_torch("arm", seed, arm)
    core = copy.deepcopy(bundle.core)
    banks: dict[str, Any] = {}
    if not spec.trainable:
        params: list = []
    elif spec.routed_experts:
        banks = install_expert_banks(core, rank=LORA_RANK, n_experts=int(k_experts))
        params = expert_bank_params(core)
    else:
        pretrained.attach_lora(core, rank=spec.rank(int(k_experts)))
        params = [p for p in core.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(lr)) if params else None
    return ArmRuntime(
        arm=arm,
        spec=spec,
        core=core,
        params=params,
        optimizer=optimizer,
        banks=banks,
        n_trainable=int(sum(p.numel() for p in params)),
        rank=spec.rank(int(k_experts)),
    )


def _optimizer_step(
    core, optimizer, prefix: Sequence[int], ids: Sequence[int],
    budget: TokenBudget, what: str = "sleep_train",
) -> float:
    """One AdamW step on one (prefix, target) sequence; returns its loss."""
    core.train()
    loss = _ce_forward(core, prefix, ids, budget, what)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    core.eval()
    return float(loss.detach())


def _train_step(
    runtime: ArmRuntime, prefix: Sequence[int], ids: Sequence[int],
    budget: TokenBudget, expert_idx: int | None = None,
) -> float:
    """One AdamW step on one (prefix, target) sequence; returns its loss."""
    if runtime.optimizer is None:
        raise RuntimeError(f"arm {runtime.arm!r} has no trainable parameters")
    if runtime.banks:
        if expert_idx is None:
            raise ValueError(f"arm {runtime.arm!r} needs an oracle expert index")
        set_active_expert(runtime.banks, expert_idx)
    return _optimizer_step(runtime.core, runtime.optimizer, prefix, ids, budget)


# ---------------------------------------------------------------------------
# store read path for one chunk
# ---------------------------------------------------------------------------
def store_prefix(
    store: SlotStore, text: str, embedder, tokenizer, config: RunnerConfig,
    k: int | None = None,
) -> list[int]:
    """Tokenized retrieved-slot prefix for ``text`` (empty when nothing stored)."""
    if len(store) == 0:
        return []
    packed = pack_context(
        store,
        query_text=text,
        query_vector=embedder.encode(text),
        arm=config.retrieval_arm,
        k=config.retrieval_k if k is None else int(k),
        slot_tokens=32,
    )
    if not packed.slots:
        return []
    prefix_text = "\n".join(store.get_record(sid).payload_raw_text for sid in packed.slots)
    ids = [int(i) for i in tokenizer.encode(prefix_text)]
    return ids[: int(config.context_token_cap)]


# ---------------------------------------------------------------------------
# evaluation of one domain under one read path
# ---------------------------------------------------------------------------
def eval_domain(
    core,
    data: DomainData,
    tokenizer,
    config: RunnerConfig,
    budget: TokenBudget,
    *,
    store: SlotStore | None = None,
    embedder=None,
    banks: Mapping[str, Any] | None = None,
    expert_idx: int | None = None,
    split: str = "eval",
    n_blocks: int | None = None,
    what: str = "eval_ce",
) -> dict:
    """Mean block CE +/- SE of one domain under one read configuration."""
    pairs = chunk_pairs(tokenizer, data.eval_text if split == "eval" else data.train_text,
                       config.seq_len)
    limit = int(n_blocks if n_blocks is not None else config.eval_blocks)
    pairs = pairs[:limit]
    if banks:
        set_active_expert(banks, int(expert_idx or 0))
    ces: list[float] = []
    for text, ids in pairs:
        prefix = store_prefix(store, text, embedder, tokenizer, config) if store is not None else []
        ces.append(_eval_ce(core, prefix, ids, budget, what))
    mean = float(np.mean(ces)) if ces else float("nan")
    se = (
        float(np.std(ces, ddof=1) / math.sqrt(len(ces)))
        if len(ces) >= 2
        else float("nan")
    )
    return {"ce": mean, "se": se, "blocks": len(ces)}


def _retain_way(
    name: str, pre: float | None, post: float | None, threshold: float = RETAIN_THRESHOLD
) -> dict:
    """One RETAIN way: post/pre CE ratio (1.0 = no forgetting), thresholded.

    A missing side is NaN = UNMEASURED, never a pass (§7.1 ruler 2).
    """
    if pre is None or post is None or not (math.isfinite(pre) and math.isfinite(post)):
        return {"ratio": float("nan"), "status": "UNMEASURED",
                "why": "one side of the ratio was not measured"}
    if post <= 0 or pre <= 0:
        return {"ratio": float("nan"), "status": "UNMEASURED",
                "why": f"undefined ratio (pre={pre!r}, post={post!r})"}
    ratio = float(pre / post)
    return {
        "ratio": ratio,
        "status": "PASS" if ratio >= threshold else "FAIL",
        "why": f"pre/post CE = {ratio:.4f} vs the {threshold} threshold",
    }


# ---------------------------------------------------------------------------
# lives and the schedule
# ---------------------------------------------------------------------------
def _stable_int(*parts: Any) -> int:
    """Stable non-negative int from the parts (sha256, never Python's hash())."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:8], "big")


def _stream_hash(items: Sequence[LifeItem]) -> str:
    digest = hashlib.sha256()
    for item in items:
        digest.update(
            repr((item.domain, item.step, item.kind, item.text, item.fact_id, item.is_probe))
            .encode("utf-8")
        )
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class Life:
    """One scheduled life: a wake stream, an order, a seed and its sleep branches."""

    life_id: str
    branches: tuple[str, ...]
    order: tuple[str, ...] | None  # None = order-free (joint)
    seed: int
    token_cap: int = TOKEN_CAP_PER_LIFE

    def __post_init__(self) -> None:
        if not self.branches:
            raise ValueError(f"life {self.life_id} has no branches")
        for branch in self.branches:
            arm_spec(branch)
        if not 1 <= int(self.token_cap) <= TOKEN_CAP_PER_LIFE:
            raise ValueError(
                f"life {self.life_id}: token_cap must be in [1, {TOKEN_CAP_PER_LIFE}], "
                f"got {self.token_cap}"
            )

    @property
    def order_free(self) -> bool:
        return self.order is None

    def to_dict(self) -> dict:
        return {
            "life_id": self.life_id,
            "branches": list(self.branches),
            "labels": [arm_spec(branch).label for branch in self.branches],
            "order": None if self.order is None else list(self.order),
            "order_free": self.order_free,
            "seed": int(self.seed),
            "token_cap": int(self.token_cap),
        }


def counterbalanced_orders(domains: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Forward and reversed domain orders (one order when the reverse is equal)."""
    domains = tuple(domains)
    if not domains:
        raise ValueError("counterbalanced orders need at least one domain")
    forward = domains
    reverse = tuple(reversed(domains))
    return (forward,) if reverse == forward else (forward, reverse)


def build_schedule(
    domains: Sequence[str],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    token_cap: int = TOKEN_CAP_PER_LIFE,
) -> list[Life]:
    """The 22-life §8 Phase 4 schedule (20 sequential + 2 order-free joint).

    Sequential families (i)-(v) x 2 counterbalanced orders x seeds, then the
    joint upper bound x seeds with no order. (iv') rides as a second branch in
    the (iv) lives (see :data:`LIFE_BRANCHES`), so no life is pruned.
    """
    orders = counterbalanced_orders(domains)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("at least one seed is required")
    lives: list[Life] = []
    for family in SEQUENTIAL_FAMILIES:
        for order in orders:
            for seed in seeds:
                lives.append(
                    Life(f"L{len(lives):02d}", LIFE_BRANCHES[family], order, seed,
                         int(token_cap))
                )
    for seed in seeds:
        lives.append(Life(f"L{len(lives):02d}", ("joint_lora",), None, seed,
                          int(token_cap)))
    return lives


def schedule_summary(lives: Sequence[Life]) -> dict:
    """Counts of a schedule: lives, arm-runs, orders, seeds."""
    sequential = [life for life in lives if not life.order_free]
    return {
        "n_lives": len(lives),
        "n_arm_runs": sum(len(life.branches) for life in lives),
        "n_sequential_lives": len(sequential),
        "n_joint_lives": len(lives) - len(sequential),
        "n_orders": len({life.order for life in sequential}),
        "orders": [list(o) for o in dict.fromkeys(life.order for life in sequential)],
        "seeds": sorted({life.seed for life in lives}),
        "arms": [spec.label for spec in ARMS],
        "families": list(SEQUENTIAL_FAMILIES) + ["joint_lora"],
        "token_cap_per_life": max((life.token_cap for life in lives), default=None),
    }


# ---------------------------------------------------------------------------
# sleep: train one branch
# ---------------------------------------------------------------------------
def train_branch(
    runtime: ArmRuntime,
    life: Life,
    domain_data: Mapping[str, DomainData],
    wake: WakeState,
    embedder,
    tokenizer,
    config: RunnerConfig,
    budget: TokenBudget,
    expert_index: Mapping[str, int],
) -> dict:
    """One sleep phase for one arm: the replay/current mix, or the joint shuffle.

    Replay chunks come from the domains already seen in this life's order; the
    store arms additionally prepend retrieved store context to every step. The
    joint arm shuffles every domain together (order-free).
    """
    spec = runtime.spec
    if runtime.optimizer is None:
        return {
            "steps": 0, "mean_loss": None, "final_loss": None,
            "reason": "store-only: no parametric update",
            "replay": spec.replay, "store_context": spec.store,
        }
    rng = random.Random(_stable_int("sleep", life.seed, life.life_id, runtime.arm))
    domains = list(life.order) if life.order is not None else sorted(expert_index)
    chunks = {
        d: _domain_chunks(domain_data[d], "train", config.seq_len, tokenizer) for d in domains
    }
    losses: list[float] = []
    replay_steps = 0

    def one_step(text: str, ids: list[int], domain: str) -> None:
        prefix = (
            store_prefix(wake.store, text, embedder, tokenizer, config)
            if spec.store
            else []
        )
        losses.append(
            _train_step(runtime, prefix, ids, budget, expert_index[domain])
        )

    if life.order is None:  # joint: order-free shuffle of every domain
        pool = [(d, pair) for d in domains for pair in chunks[d]]
        rng.shuffle(pool)
        for domain, (text, ids) in pool[: int(config.steps_per_domain) * len(domains)]:
            one_step(text, ids, domain)
    else:
        seen: dict[str, list[tuple[str, list[int]]]] = {}
        for position, domain in enumerate(domains):
            earlier = domains[:position]
            for _ in range(int(config.steps_per_domain)):
                if spec.replay and earlier:
                    for _ in range(int(config.replay_per_domain)):
                        replay_domain = rng.choice(earlier)
                        pool = seen.get(replay_domain) or chunks[replay_domain]
                        text, ids = rng.choice(pool)
                        one_step(text, ids, replay_domain)
                        replay_steps += 1
                text, ids = rng.choice(chunks[domain])
                one_step(text, ids, domain)
            seen[domain] = chunks[domain]
    return {
        "steps": len(losses),
        "replay_steps": replay_steps,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "final_loss": losses[-1] if losses else None,
        "replay": spec.replay,
        "store_context": spec.store,
        "rank": runtime.rank,
        "n_experts": len(next(iter(runtime.banks.values())).experts) if runtime.banks else 0,
    }


# ---------------------------------------------------------------------------
# one branch: sleep + every read way + the metrics
# ---------------------------------------------------------------------------
def _finite_mean(values: Iterable[float]) -> float:
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def run_branch(
    branch: str,
    life: Life,
    bundle: CoreBundle,
    wake: WakeState,
    embedder,
    domain_data: Mapping[str, DomainData],
    config: RunnerConfig,
    k_experts: int,
    budget: TokenBudget,
    pre_ce: Mapping[str, dict],
    pre_store_ce: Mapping[str, dict],
    expert_index: Mapping[str, int],
) -> dict:
    """Sleep one arm, then measure every read path the arm exposes."""
    tokenizer = bundle.tokenizer
    spec = arm_spec(branch)
    domains = tuple(life.order) if life.order is not None else tuple(sorted(expert_index))
    spent_before = budget.spent
    runtime = build_arm_runtime(
        bundle, branch, k_experts=k_experts, lr=config.lr, seed=life.seed
    )
    sleep = train_branch(
        runtime, life, domain_data, wake, embedder, tokenizer, config, budget,
        expert_index,
    )

    full: dict[str, dict] = {}
    experts: dict[str, dict] = {}
    for domain in domains:
        data = domain_data[domain]
        idx = expert_index[domain]
        if runtime.optimizer is not None:
            experts[domain] = eval_domain(
                runtime.core, data, tokenizer, config, budget,
                banks=runtime.banks, expert_idx=idx, what="eval_experts",
            )
        else:
            experts[domain] = {"ce": float("nan"), "se": float("nan"), "blocks": 0}
        full[domain] = eval_domain(
            runtime.core, data, tokenizer, config, budget,
            store=wake.store if spec.store else None,
            embedder=embedder, banks=runtime.banks, expert_idx=idx,
            what="eval_full",
        )

    # --- RETAIN, 3 ways: core-only / +store / +experts ---------------------
    replay: list[tuple[str, str, list[int]]] = []
    for domain in domains[:-1]:
        pairs = _domain_chunks(domain_data[domain], "eval", config.seq_len, tokenizer)
        if pairs:
            replay.append((domain, pairs[0][0], pairs[0][1]))
    if not replay:
        pairs = _domain_chunks(domain_data[domains[-1]], "eval", config.seq_len, tokenizer)
        if pairs:
            replay.append((domains[-1], pairs[0][0], pairs[0][1]))

    def replay_ce(core, with_store: bool) -> float:
        if not replay:
            return float("nan")
        ces = []
        for domain, text, ids in replay:
            prefix = (
                store_prefix(wake.store, text, embedder, tokenizer, config)
                if with_store
                else []
            )
            ces.append(_eval_ce(core, prefix, ids, budget, "retain"))
        return float(np.mean(ces))

    pre_core = replay_ce(bundle.core, False)
    pre_store_retain = replay_ce(bundle.core, True)
    post_core = replay_ce(bundle.core, False)
    post_store_retain = replay_ce(bundle.core, True)
    post_experts = float("nan")
    if runtime.optimizer is not None:
        ces = []
        for domain, _text, ids in replay:
            if runtime.banks:
                set_active_expert(runtime.banks, expert_index[domain])
            ces.append(_eval_ce(runtime.core, [], ids, budget, "retain"))
        post_experts = float(np.mean(ces))

    retain = {
        "core": _retain_way("core", pre_core, post_core),
        "store": _retain_way("store", pre_store_retain, post_store_retain),
        "experts": _retain_way("experts", pre_core, post_experts),
        "note": (
            "post/pre CE ratio per read way (1.0 = no forgetting). core-only and "
            "+store read the frozen core, so they cannot change by construction; "
            "+experts reads the trained adapter (for routed arms, the routed bank). "
            "NaN = UNMEASURED, never a pass."
        ),
        "replay_chunks": len(replay),
    }

    # --- acquisition split: store path vs parametric path ------------------
    new_domain = domains[-1]
    core_new = float(pre_ce[new_domain]["ce"])
    store_new = float(pre_store_ce[new_domain]["ce"])
    param_new = float(experts[new_domain]["ce"])
    acquisition = {
        "new_domain": new_domain,
        "core_ce": core_new,
        "store_path_ce": store_new,
        "parametric_path_ce": param_new,
        "store_path_gain": core_new - store_new if math.isfinite(store_new) else float("nan"),
        "parametric_path_gain": core_new - param_new if math.isfinite(param_new) else float("nan"),
        "note": (
            "gain = core CE - path CE on the newest domain (positive = the path "
            "helps); store-path acquisition is instant by construction, the "
            "parametric path is the one that must generalise"
        ),
    }

    # --- NO-REGRESSION -----------------------------------------------------
    deltas = {
        domain: float(full[domain]["ce"]) - float(pre_ce[domain]["ce"])
        for domain in domains
        if math.isfinite(full[domain]["ce"]) and math.isfinite(pre_ce[domain]["ce"])
    }
    delta = float(np.mean(list(deltas.values()))) if deltas else float("nan")
    se_pre = [pre_ce[d]["se"] for d in domains if math.isfinite(pre_ce[d]["se"])]
    se_post = [full[d]["se"] for d in domains if math.isfinite(full[d]["se"])]
    pilot_se = None
    if se_pre and se_post:
        pilot_se = math.sqrt(
            float(np.mean(np.square(se_pre))) + float(np.mean(np.square(se_post)))
        )
    no_regression = no_regression_verdict(
        delta if math.isfinite(delta) else None, pilot_se
    )
    no_regression.update(
        {
            "per_domain_delta": deltas,
            "bound_rule": "dCE <= max(+0.02 nats/B, 2 x pilot SE)",
            "pilot_se_source": (
                "ESTIMATE: sqrt(mean(se_pre^2) + mean(se_post^2)) from the per-block "
                "CE SEs; a real pilot must supply the pilot SE before any real run"
            ),
            "delta_read_path": (
                "post - pre CE on every domain under the arm's own read path; the "
                "pre reference is each domain's pre-life base-core CE"
            ),
        }
    )

    return {
        "arm": branch,
        "label": spec.label,
        "rank": runtime.rank,
        "n_trainable": runtime.n_trainable,
        "per_expert": runtime.per_expert,
        "n_experts": (
            len(next(iter(runtime.banks.values())).experts) if runtime.banks else 0
        ),
        "sleep": sleep,
        "full": full,
        "experts": experts,
        "retain": retain,
        "acquisition_split": acquisition,
        "no_regression": no_regression,
        "tokens_spent": budget.spent - spent_before,
    }


# ---------------------------------------------------------------------------
# one life
# ---------------------------------------------------------------------------
def run_life(
    life: Life,
    bundle: CoreBundle,
    embedder,
    domain_data: Mapping[str, DomainData],
    config: RunnerConfig,
    k_experts: int,
    expert_index: Mapping[str, int],
) -> dict:
    """Run one life: wake (store + surprise) -> pre evals -> every branch."""
    _require_torch("run_life")
    budget = TokenBudget(life.token_cap)
    _seed_torch("wake", life.life_id, life.seed)
    domains = tuple(life.order) if life.order is not None else tuple(sorted(expert_index))
    wake = new_wake()
    items = life_items(domain_data, domains)
    stream_hash = _stream_hash(items)
    run_wake(
        items, wake, bundle.core, bundle.tokenizer, embedder, stream_hash, budget
    )
    audit = wake.audit()
    if not audit["clean"]:
        raise QuarantineViolation(
            f"life {life.life_id}: probe/query text reached the store or the "
            f"surprise buffer: {audit}"
        )
    pre_ce = {
        domain: eval_domain(
            bundle.core, domain_data[domain], bundle.tokenizer, config, budget,
            what="eval_pre",
        )
        for domain in domains
    }
    pre_store_ce = {
        domain: eval_domain(
            bundle.core, domain_data[domain], bundle.tokenizer, config, budget,
            store=wake.store, embedder=embedder, what="eval_pre_store",
        )
        for domain in domains
    }
    branches: dict[str, dict] = {}
    for branch in life.branches:
        branches[branch] = run_branch(
            branch, life, bundle, wake, embedder, domain_data, config,
            k_experts, budget, pre_ce, pre_store_ce, expert_index,
        )
    return {
        "life": life.to_dict(),
        "embedder": str(embedder.encoder_version_hash),
        "wake": {
            "stream_hash": stream_hash,
            "items": len(items),
            "slots_written": wake.written,
            "quarantined_items": wake.quarantined,
            "surprise_entries": len(wake.surprise),
            "audit": audit,
            "guard": wake.guard.to_dict(),
        },
        "pre": pre_ce,
        "pre_store": pre_store_ce,
        "branches": branches,
        "tokens": budget.ledger(),
    }


# ---------------------------------------------------------------------------
# headroom gate (§7.1 ruler 6), before any life
# ---------------------------------------------------------------------------
def _block_ids(tokenizer, text: str, seq_len: int) -> list[list[int]]:
    """Consecutive ``seq_len + 1`` token blocks (each scores seq_len positions)."""
    ids = [int(i) for i in tokenizer.encode(text)]
    width = int(seq_len) + 1
    return [ids[start: start + width] for start in range(0, len(ids) - width + 1, int(seq_len))]


def record_headroom_decisions(
    base_ce: Mapping[str, float],
    joint_ce: Mapping[str, float],
    pilot_se: float | Mapping[str, float],
    *,
    margin_se: float = HEADROOM_MARGIN_SE,
    domain_specs: Mapping[str, DomainSpec] | None = None,
) -> dict:
    """Apply §7.1 ruler 6 and record every per-domain decision.

    ``headroom_gate`` decides keep/drop (gap >= margin x pilot SE); this adds
    the provenance the run card needs: each domain's source and recorded
    contamination risk. Pure - the measured numbers come from the caller.
    """
    decisions = pretrained.headroom_gate(
        base_ce, joint_ce, pilot_se, margin_se=float(margin_se)
    )
    specs = domain_specs if domain_specs is not None else DOMAIN_BY_NAME
    domains: dict[str, dict] = {}
    for name in sorted(decisions):
        spec = specs.get(name)
        domains[name] = {
            "source": spec.source if spec else "custom",
            "contamination_risk": (
                spec.contamination_risk if spec else "not classified"
            ),
            "base_ce": float(base_ce[name]),
            "joint_ce": float(joint_ce[name]),
            "pilot_se": (
                float(pilot_se[name])
                if isinstance(pilot_se, Mapping)
                else float(pilot_se)
            ),
            "decision": decisions[name]["decision"],
            "gap": decisions[name]["gap"],
            "threshold": decisions[name]["threshold"],
            "reason": decisions[name]["reason"],
        }
    kept = [name for name in sorted(domains) if domains[name]["decision"] == "keep"]
    return {
        "margin_se": float(margin_se),
        "decisions_recorded": True,
        "rule": "keep iff base CE - joint CE >= margin x pilot SE (§7.1 ruler 6)",
        "domains": domains,
        "kept": kept,
        "dropped": [name for name in sorted(domains) if name not in kept],
    }


def run_headroom_gate(
    bundle: CoreBundle,
    domain_data: Mapping[str, DomainData],
    config: RunnerConfig,
    seed: int = 0,
) -> dict:
    """Per domain: base-core CE vs joint-LoRA CE -> :func:`headroom_gate`.

    Exactly the plan's ruler 6: the joint CE comes from a short rank-16 LoRA
    training pass over every domain's train split; the pilot SE is the SE of
    the per-block eval CE; the margin is pre-registered (5 x SE by default).
    Every decision is returned with its source and contamination risk.
    """
    _require_torch("run_headroom_gate")
    core = copy.deepcopy(bundle.core)
    tokenizer = bundle.tokenizer
    budget = TokenBudget(config.token_cap)

    def block_ces(data: DomainData) -> list[float]:
        blocks = _block_ids(tokenizer, data.eval_text, config.seq_len)
        if not blocks:
            raise ValueError(
                f"domain {data.name!r}: the eval split is too short for the "
                f"headroom gate (need > {config.seq_len} tokens)"
            )
        return [_eval_ce(core, [], block, budget, "headroom_base") for block in blocks]

    base_ce: dict[str, float] = {}
    pilot_se: dict[str, float] = {}
    for name, data in domain_data.items():
        losses = block_ces(data)
        base_ce[name] = float(np.mean(losses))
        if len(losses) < 2:
            raise ValueError(f"domain {name!r}: pilot SE needs >= 2 eval blocks")
        pilot_se[name] = float(np.std(losses, ddof=1) / math.sqrt(len(losses)))

    pretrained.attach_lora(core, rank=LORA_RANK)
    params = [p for p in core.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(config.lr))
    _seed_torch("headroom", seed)
    rng = random.Random(_stable_int("headroom", seed))
    chunks = {
        name: chunk_pairs(tokenizer, data.train_text, config.seq_len)
        for name, data in domain_data.items()
    }
    names = sorted(chunks)
    loss_curve: list[dict] = []
    # Explicit per-domain steps: every domain gets exactly
    # headroom_steps_per_domain optimizer steps (no round-robin modulo).
    for name in names:
        if not chunks[name]:
            continue
        for domain_step in range(int(config.headroom_steps_per_domain)):
            _text, ids = rng.choice(chunks[name])
            loss = _optimizer_step(core, optimizer, [], ids, budget, "headroom_train")
            loss_curve.append(
                {
                    "step": len(loss_curve),
                    "domain": name,
                    "domain_step": domain_step,
                    "loss": float(loss),
                }
            )

    joint_ce: dict[str, float] = {}
    for name, data in domain_data.items():
        losses = block_ces(data)
        joint_ce[name] = float(np.mean(losses))

    recorded = record_headroom_decisions(
        base_ce, joint_ce, pilot_se, margin_se=float(config.margin_se)
    )
    return {
        **recorded,
        "steps_per_domain": int(config.headroom_steps_per_domain),
        "headroom_steps_per_domain": int(config.headroom_steps_per_domain),
        "loss_curve": loss_curve,
        "rank": LORA_RANK,
        "lora_params": pretrained.count_trainable_parameters(core),
        "tokens": budget.ledger(),
        "pilot_se_note": "pilot SE = SE of the per-block eval CE (>= 2 blocks)",
        "loss_curve_note": (
            "one entry per headroom optimizer step: global step, domain, that "
            "domain's step index and the training loss"
        ),
    }


# ---------------------------------------------------------------------------
# the whole schedule -> artefact
# ---------------------------------------------------------------------------
def git_sha(root: Path = REPO_ROOT) -> str | None:
    """HEAD sha, or None when git / the repo is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def run_schedule(
    config: RunnerConfig = DRY_RUN_CONFIG,
    *,
    core_spec: CoreSpec | None = None,
    repo_root: Path = REPO_ROOT,
    mode: str | None = None,
) -> dict:
    """Headroom gate -> 22-life schedule -> per-life metrics -> run card.

    ``mode`` defaults to "dry-run" for the constructed fake core and "real"
    for a loaded checkpoint. The real path is selectable but never executed by
    the tests (they patch ``PretrainedCore.from_pretrained`` to raise).
    """
    core_spec = core_spec or CoreSpec()
    mode = mode or ("dry-run" if core_spec.kind == "fake" else "real")
    if mode == "dry-run" and core_spec.kind != "fake":
        raise ValueError(
            "dry-run mode only builds the constructed fake core; "
            "use --core real to load a local checkpoint"
        )
    bundle = make_core_bundle(core_spec, seed=0)
    embedder = select_embedder(config.embedder)
    domain_data = load_domains(
        config.domain_names,
        seed=0,
        max_bytes=int(config.max_domain_bytes),
        synthetic_steps=int(config.synthetic_steps),
        repo_root=repo_root,
    )
    headroom = run_headroom_gate(bundle, domain_data, config)
    kept = headroom["kept"]
    if len(kept) < 2:
        raise ValueError(
            "counterbalanced orders need >= 2 domains with headroom; kept "
            f"{kept} (decisions: {headroom['domains']})"
        )
    k_experts = int(config.k_experts) if config.k_experts is not None else len(kept)
    if k_experts < len(kept):
        raise ValueError(
            f"k_experts={k_experts} cannot cover {len(kept)} kept domains for oracle routing"
        )
    expert_index = {name: i for i, name in enumerate(sorted(kept))}

    schedule = build_schedule(kept, config.seeds, config.token_cap)
    lives = [
        run_life(life, bundle, embedder, domain_data, config, k_experts, expert_index)
        for life in schedule
    ]

    joint_cells: dict[str, list[float]] = {}
    for life in lives:
        for name, branch in life["branches"].items():
            if name == "joint_lora":
                for domain, cell in branch["full"].items():
                    if math.isfinite(cell["ce"]):
                        joint_cells.setdefault(domain, []).append(float(cell["ce"]))
    joint_reference = {
        domain: float(np.mean(values)) for domain, values in joint_cells.items()
    }
    for life in lives:
        for branch in life["branches"].values():
            gaps = {}
            for domain, cell in branch["full"].items():
                reference = joint_reference.get(domain)
                gaps[domain] = {
                    "ce": float(cell["ce"]),
                    "joint_ce": reference,
                    "gap": (
                        float(cell["ce"]) - reference
                        if reference is not None and math.isfinite(cell["ce"])
                        else float("nan")
                    ),
                }
            branch["gap_to_joint"] = gaps
            branch["gap_to_joint_mean"] = _finite_mean(
                cell["gap"] for cell in gaps.values()
            )

    param_counts: dict[str, int] = {}
    for life in lives:
        for name, branch in life["branches"].items():
            param_counts.setdefault(name, int(branch["n_trainable"]))
    iv = param_counts.get("store_replay_single_lora")
    iv_prime = param_counts.get("store_replay_single_lora_matched")
    v = param_counts.get("store_oracle_experts")
    param_match = {
        "iv": iv,
        "iv_prime": iv_prime,
        "v": v,
        "iv_prime_equals_v": (
            iv_prime is not None and v is not None and int(iv_prime) == int(v)
        ),
        "k_experts": k_experts,
        "rule": "rank(iv') = 16 x K = the trainable params of K rank-16 experts",
    }

    scheduling = schedule_summary(schedule)
    quarantine_summary = {
        "lives_checked": len(lives),
        "clean": all(life["wake"]["audit"]["clean"] for life in lives),
        "quarantined_items": sum(life["wake"]["quarantined_items"] for life in lives),
        "violations": sum(life["wake"]["guard"]["violations"] for life in lives),
        "rule": (
            "probe facts and recall-query text never enter the store or the "
            "surprise buffer (guard raises on any attempt)"
        ),
    }
    run_card = {
        "tool": "run_4m_life",
        "plan": "TMT-UNIFIED-PLAN.md §8 Phase 4 (4M) + §7.1 ruler 6",
        "mode": mode,
        "git_sha": git_sha(repo_root),
        "config_hash": config.hash(),
        "config": config.to_dict(),
        "core": bundle.name,
        "core_source": bundle.source,
        "tokenizer": tokenizer_provenance(bundle.tokenizer),
        "core_params": (
            int(sum(p.numel() for p in bundle.core.parameters()))
            if bundle.source == "fake"
            else int(bundle.core.num_parameters())
        ),
        "embedder": str(embedder.encoder_version_hash),
        "embedder_is_stand_in": str(embedder.encoder_version_hash).startswith("stand-in:"),
        "seeds": list(config.seeds),
        "orders": scheduling["orders"],
        "n_orders": scheduling["n_orders"],
        "domains": {
            name: {
                "source": headroom["domains"][name]["source"],
                "contamination_risk": headroom["domains"][name]["contamination_risk"],
                "headroom": {
                    key: headroom["domains"][name][key]
                    for key in ("decision", "gap", "threshold", "pilot_se", "reason")
                },
            }
            for name in sorted(headroom["domains"])
        },
        "kept_domains": kept,
        "dropped_domains": headroom["dropped"],
        "headroom_decisions_recorded": headroom["decisions_recorded"],
        "k_experts": k_experts,
        "token_cap_per_life": int(config.token_cap),
        "n_lives": scheduling["n_lives"],
        "n_arm_runs": scheduling["n_arm_runs"],
        "schedule_summary": scheduling,
        "arm_param_counts": param_counts,
        "param_match": param_match,
        "quarantine": quarantine_summary,
        "iv_prime_host": (
            "(iv') runs as the second sleep branch of each (iv) life: same wake "
            "stream, store, order and seed, so the plan's 22-life budget holds and "
            "(iv') is never the arm that gets pruned"
        ),
        "joint_capacity_note": (
            "(vi) uses rank 16 x K, matched to the largest sequential arm (v)/(iv')"
        ),
        "real_core_path": (
            "selectable with --core real --model-dir <dir> --tokenizer-json <file> "
            "(an HF tokenizer.json or a 256-entry byte map); NOT executed by the "
            "dry-run or the tests"
        ),
    }
    return {
        "tool": "run_4m_life",
        "plan": "TMT-UNIFIED-PLAN.md §8 Phase 4 (4M) + §7.1 ruler 6",
        "mode": mode,
        "run_card": run_card,
        "headroom": headroom,
        "schedule": [life.to_dict() for life in schedule],
        "lives": lives,
    }


def run_headroom_only(
    config: RunnerConfig = DRY_RUN_CONFIG,
    *,
    core_spec: CoreSpec | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Headroom gate alone -> gate artefact (no lives, no schedule).

    The pre-registered gate config is measured and recorded exactly as
    :func:`run_headroom_gate` produces it (per-domain base/joint CE, gap, SE,
    threshold, decision and the full per-step loss curve). The 22-life schedule
    is never built here, so a passing gate can never start life work.
    """
    core_spec = core_spec or CoreSpec()
    mode = "dry-run" if core_spec.kind == "fake" else "real"
    bundle = make_core_bundle(core_spec, seed=0)
    domain_data = load_domains(
        config.domain_names,
        seed=0,
        max_bytes=int(config.max_domain_bytes),
        synthetic_steps=int(config.synthetic_steps),
        repo_root=repo_root,
    )
    started = time.monotonic()
    headroom = run_headroom_gate(bundle, domain_data, config)
    elapsed_s = time.monotonic() - started
    core_params = (
        int(sum(p.numel() for p in bundle.core.parameters()))
        if bundle.source == "fake"
        else int(bundle.core.num_parameters())
    )
    return {
        "tool": "run_4m_life",
        "kind": "4m_headroom_gate",
        "plan": "TMT-UNIFIED-PLAN.md §7.1 ruler 6 (headroom gate) - gate only, no lives",
        "mode": mode,
        "device": "cpu",
        "git_sha": git_sha(repo_root),
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "config": config.to_dict(),
        "config_hash": config.hash(),
        "config_hash_method": (
            "tmt3.config.hash_payload(RunnerConfig.to_dict()) = sha256 of the "
            "canonical JSON (sorted keys, no whitespace, ensure_ascii)"
        ),
        "core": {
            "name": bundle.name,
            "source": bundle.source,
            "params": core_params,
            "tokenizer": tokenizer_provenance(bundle.tokenizer),
        },
        "domains_requested": list(config.domain_names),
        "elapsed_s": round(elapsed_s, 2),
        "result": headroom,
    }


def format_headroom_summary(artifact: Mapping) -> str:
    """Compact gate-only summary: config hash, steps/domain, decisions, curve."""
    result = artifact["result"]
    lines = [
        f"mode: {artifact['mode']}  core: {artifact['core']['name']}  "
        f"config: {artifact['config_hash'][:12]}  "
        f"steps/domain: {result['headroom_steps_per_domain']}  "
        f"margin: {result['margin_se']:g} x SE",
        f"kept: {result['kept']}  dropped: {result['dropped']}  "
        f"loss_curve entries: {len(result['loss_curve'])}  "
        f"elapsed: {artifact['elapsed_s']}s",
    ]
    for name, cell in result["domains"].items():
        lines.append(
            f"  {name:<13} {cell['decision']:<4} gap={cell['gap']:+.4f} "
            f"threshold={cell['threshold']:.4f}  base={cell['base_ce']:.4f} "
            f"joint={cell['joint_ce']:.4f}  SE={cell['pilot_se']:.4f}"
        )
    return "\n".join(lines)


def _jsonable(payload):
    """Recursively convert numpy scalars/arrays so the artefact always dumps."""
    if isinstance(payload, Mapping):
        return {str(key): _jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_jsonable(value) for value in payload]
    if isinstance(payload, np.integer):
        return int(payload)
    if isinstance(payload, np.floating):
        return float(payload)
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, np.bool_):
        return bool(payload)
    return payload


def write_artifact(artifact: Mapping, path: Path) -> Path:
    """Write the JSON artefact atomically (results/*.json is gitignored)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(_jsonable(artifact), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------
def format_summary(artifact: Mapping) -> str:
    """Compact human-readable summary: headroom decisions + lives."""
    card = artifact["run_card"]
    lines = [
        f"mode: {artifact['mode']}  core: {card['core']}  embedder: {card['embedder']}",
        f"lives: {card['n_lives']}  arm-runs: {card['n_arm_runs']}  "
        f"orders: {card['n_orders']}  seeds: {card['seeds']}  "
        f"token cap/life: {card['token_cap_per_life']:,}",
        f"param-match (iv')={card['param_match']['iv_prime']} vs "
        f"(v)={card['param_match']['v']}: "
        f"{'MATCHED' if card['param_match']['iv_prime_equals_v'] else 'MISMATCH'}",
        "",
        f"headroom (§7.1.6, margin 5 x pilot SE, "
        f"{artifact['headroom']['headroom_steps_per_domain']} steps/domain):",
    ]
    for name, cell in artifact["headroom"]["domains"].items():
        lines.append(
            f"  {name:<13} {cell['decision']:<4} gap={cell['gap']:+.4f} "
            f"threshold={cell['threshold']:.4f}  base={cell['base_ce']:.4f} "
            f"joint={cell['joint_ce']:.4f}"
        )
    lines.append("")
    lines.append("lives:")
    for life in artifact["lives"]:
        meta = life["life"]
        order = "order-free" if meta["order"] is None else ">".join(meta["order"])
        spent = life["tokens"]["spent"]
        for branch in life["branches"].values():
            lines.append(
                f"  {meta['life_id']} seed={meta['seed']} {order:<20} "
                f"{branch['label']:<5} {branch['arm']:<32} "
                f"params={branch['n_trainable']:>8} gap2joint={branch['gap_to_joint_mean']:+.4f} "
                f"retain[core/store/exp]="
                f"{branch['retain']['core']['ratio']:.3f}/"
                f"{branch['retain']['store']['ratio']:.3f}/"
                f"{branch['retain']['experts']['ratio']:.3f} "
                f"no-reg={branch['no_regression']['status']}"
            )
        lines.append(f"       tokens={spent:,} / {life['tokens']['cap']:,}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/run_4m_life.py",
        description="Track 4M life runner: arms (i)-(vi), 22 lives, headroom gate.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="constructed tiny core (default); never loads a checkpoint",
    )
    parser.add_argument(
        "--core", choices=("fake", "real"), default=None,
        help="'fake' (default) = constructed tiny core; 'real' = local SmolLM2 checkpoint",
    )
    parser.add_argument("--model-dir", default=None, help="real core checkpoint directory")
    parser.add_argument(
        "--tokenizer-json", default=None,
        help=(
            "real core tokenizer: a full HF tokenizer.json (BPE) or a "
            "256-entry byte -> id mapping"
        ),
    )
    parser.add_argument("--domains", nargs="+", default=None, choices=DOMAIN_NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--k-experts", type=int, default=None)
    parser.add_argument("--token-cap", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="sleep steps per domain")
    parser.add_argument(
        "--headroom-steps-per-domain", type=int, default=None,
        help="headroom gate optimizer steps per domain (replaces --headroom-steps)",
    )
    parser.add_argument(
        "--headroom-steps", type=int, default=None, help=argparse.SUPPRESS,
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="print the full artefact")
    parser.add_argument(
        "--headroom-only", action="store_true",
        help=(
            "run ONLY the headroom gate (no lives, no schedule) and write the "
            "gate artefact; a passing gate never starts life work"
        ),
    )
    args = parser.parse_args(argv)
    if args.headroom_steps is not None:
        parser.error(
            "--headroom-steps was replaced by --headroom-steps-per-domain (a "
            "per-domain budget, not a round-robin total); pass "
            "--headroom-steps-per-domain N instead"
        )

    core_kind = args.core or "fake"
    if args.dry_run:
        if core_kind == "real":
            parser.error("--dry-run conflicts with --core real")
        core_kind = "fake"
    if core_kind == "real" and not args.model_dir:
        parser.error("--core real needs --model-dir")

    overrides: dict[str, Any] = {}
    if args.domains:
        overrides["domain_names"] = tuple(args.domains)
    if args.seeds:
        overrides["seeds"] = tuple(args.seeds)
    if args.k_experts is not None:
        overrides["k_experts"] = args.k_experts
    if args.token_cap is not None:
        overrides["token_cap"] = args.token_cap
    if args.steps is not None:
        overrides["steps_per_domain"] = args.steps
    if args.headroom_steps_per_domain is not None:
        overrides["headroom_steps_per_domain"] = args.headroom_steps_per_domain
    config = replace(DRY_RUN_CONFIG, **overrides)

    spec = CoreSpec(kind=core_kind, model_dir=args.model_dir,
                    tokenizer_json=args.tokenizer_json)
    if args.headroom_only:
        artifact = run_headroom_only(config, core_spec=spec)
        print(format_headroom_summary(artifact))
        if args.json:
            print(json.dumps(_jsonable(artifact), indent=2))
        if args.out is not None:
            path = write_artifact(artifact, args.out)
            print(f"\nwrote {path}")
        return 0
    artifact = run_schedule(config, core_spec=spec)
    print(format_summary(artifact))
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2))
    if args.out is not None:
        path = write_artifact(artifact, args.out)
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
