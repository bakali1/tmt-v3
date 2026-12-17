"""MiniLM embedder: the D2-locked frozen addressing embedder (torch-only).

Unified plan §4.3 (frozen embedder), §4.2 (slot/query inputs <=128 wordpieces),
§8 Phase 0 deliverable 4 and §11 D2. The locked snapshot is
all-MiniLM-L6-v2 (6 BERT layers, hidden 384, 12 heads, mean pooling, L2
normalisation); ``tools/check_embedder.py`` computes the D2 encoder hash over
everything that defines the address space.

No transformers: the BERT forward pass is implemented directly in torch from
the safetensors state dict (the same offline-CPU torch build as the tracer,
imported from ``$TMT_TORCH_SITE`` when torch is not on the path). onnxruntime
is not usable in the Phase-1 venv, hence torch.

``encoder_version_hash`` starts with ``minilm:`` and embeds the locked D2 hash,
so :meth:`~tmt3.store.embedding.EmbedderProtocol` consumers can tell a locked
MiniLM address space from the ``stand-in:`` hashing embedder.

Inputs are capped at :data:`MAX_WORDPIECES` wordpieces (the BERT WordPiece
tokenizer from ``tools/check_embedder.py`` is reused when importable; a small
greedy fallback over ``tokenizer.json`` is used otherwise). Text above the cap
raises :class:`EmbedderInputTooLong` - it is never silently truncated out of
its key vector.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import unicodedata
from pathlib import Path

import numpy as np

#: Cap on every slot/query input, in wordpieces (unified plan §4.2, §11).
MAX_WORDPIECES = 128
#: Dimension of the frozen address space (§4.3).
EMBEDDING_DIM = 384
#: The D2-locked encoder hash of the offline snapshot (tools/check_embedder.py).
LOCKED_ENCODER_HASH = (
    "50131cfb8d6a820386fd1e3208ae9d5cac57fbc9f98d71ff0fa3f57d17c7292d"
)
#: BERT layer-norm epsilon (config.json of the locked snapshot).
LAYER_NORM_EPS = 1e-12
#: Where the locked snapshot lives when no environment variable overrides it.
DEFAULT_MODEL_DIRS = ("~/models/all-MiniLM-L6-v2",)

_SAFETENSORS_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
}


class EmbedderInputTooLong(ValueError):
    """An embedder input exceeds the locked wordpiece cap."""


# ---------------------------------------------------------------------------
# offline environment
# ---------------------------------------------------------------------------
def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch
        return torch
    except ModuleNotFoundError:
        site = os.environ.get("TMT_TORCH_SITE")
        if not site:
            return None
        if site not in sys.path:
            sys.path.append(site)
        try:
            import torch
            return torch
        except ModuleNotFoundError:
            return None


def find_model_dir(explicit: str | os.PathLike | None = None) -> Path:
    """The locked MiniLM snapshot: explicit path, $TMT_MINILM_DIR/$TMT_EMBEDDER_DIR, default."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for var in ("TMT_MINILM_DIR", "TMT_EMBEDDER_DIR"):
        value = os.environ.get(var)
        if value:
            candidates.extend(Path(part) for part in value.split(os.pathsep) if part)
    candidates.extend(Path(path) for path in DEFAULT_MODEL_DIRS)
    for path in candidates:
        path = path.expanduser()
        if (path / "model.safetensors").is_file() and (path / "tokenizer.json").is_file():
            return path
    raise FileNotFoundError(
        "no all-MiniLM-L6-v2 snapshot with model.safetensors + tokenizer.json "
        f"found in {[str(path) for path in candidates]}; set TMT_MINILM_DIR"
    )


# ---------------------------------------------------------------------------
# safetensors (no safetensors dependency: header JSON + raw buffer)
# ---------------------------------------------------------------------------
def load_safetensors(path: str | os.PathLike, torch):
    """Read a .safetensors file into ``{name: torch.Tensor}`` (CPU, fp32)."""
    tensors = {}
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = _SAFETENSORS_DTYPES.get(meta["dtype"])
            if dtype is None:
                raise ValueError(f"unsupported safetensors dtype {meta['dtype']!r} for {name}")
            start, end = meta["data_offsets"]
            handle.seek(data_start + start)
            array = np.frombuffer(handle.read(end - start), dtype=dtype)
            tensors[name] = torch.from_numpy(array.reshape(meta["shape"]).copy())
    return tensors


# ---------------------------------------------------------------------------
# wordpiece tokenization (reuse the Phase-0 tool when importable)
# ---------------------------------------------------------------------------
def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


class _GreedyWordPiece:
    """Fallback BERT-uncased wordpiece tokenizer over a ``tokenizer.json`` vocab.

    Basic tokenization (lowercase, accent strip, whitespace/punctuation split)
    then greedy longest-match with ``##`` continuations - the same algorithm as
    the Phase-0 tool, kept minimal so the embedder works without ``tools/``.
    """

    def __init__(self, vocab: dict, unk_token: str = "[UNK]",
                 continuing_prefix: str = "##", max_chars_per_word: int = 100):
        self.vocab = vocab
        self.unk_token = unk_token
        self.continuing_prefix = continuing_prefix
        self.max_chars_per_word = max_chars_per_word

    @classmethod
    def from_model_dir(cls, model_dir):
        data = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
        model = data["model"]
        normalizer = data.get("normalizer") or {}
        return cls(
            model["vocab"],
            unk_token=model.get("unk_token", "[UNK]"),
            continuing_prefix=model.get("continuing_subword_prefix", "##"),
        )

    def _basic_tokens(self, text: str):
        text = "".join(
            " " if ch.isspace() else ch
            for ch in text
            if not unicodedata.category(ch).startswith("C")
        ).lower()
        text = "".join(
            ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch)
        )
        tokens = []
        for word in text.split():
            current = ""
            for ch in word:
                if _is_punctuation(ch):
                    if current:
                        tokens.append(current)
                        current = ""
                    tokens.append(ch)
                else:
                    current += ch
            if current:
                tokens.append(current)
        return tokens

    def _wordpiece(self, token: str):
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

    def tokenize(self, text: str):
        out = []
        for token in self._basic_tokens(text):
            out.extend(self._wordpiece(token))
        return out

    def encode(self, text: str):
        return [self.vocab.get(piece, self.vocab.get(self.unk_token, 0))
                for piece in self.tokenize(text)]

    def __call__(self, text: str):
        return self.encode(text)


def load_tokenizer(model_dir):
    """The BERT WordPiece tokenizer of the snapshot.

    Reuses ``tools/check_embedder.py``'s :class:`WordPieceTokenizer` when that
    module is importable (repo checkout); falls back to :class:`_GreedyWordPiece`.
    """
    try:
        from check_embedder import WordPieceTokenizer
        return WordPieceTokenizer.from_model_dir(model_dir)
    except ImportError:
        pass
    tools = Path(__file__).resolve().parents[3] / "tools"
    if tools.is_dir():
        if str(tools) not in sys.path:
            sys.path.insert(0, str(tools))
        try:
            from check_embedder import WordPieceTokenizer
            return WordPieceTokenizer.from_model_dir(model_dir)
        except ImportError:
            pass
    return _GreedyWordPiece.from_model_dir(model_dir)


# ---------------------------------------------------------------------------
# the embedder
# ---------------------------------------------------------------------------
class MinilmEmbedder:
    """Frozen all-MiniLM-L6-v2 encoder: ``encode(text) -> 384-d unit vector``.

    Deterministic (eval mode, no dropout), CPU-first. ``encoder_version_hash``
    is the D2 lock stamp: ``minilm:locked:<first 16 hex of the locked hash>``.
    """

    encoder_version_hash = f"minilm:locked:{LOCKED_ENCODER_HASH[:16]}"
    dim = EMBEDDING_DIM

    def __init__(
        self,
        model_dir: str | os.PathLike | None = None,
        max_wordpieces: int = MAX_WORDPIECES,
    ) -> None:
        if isinstance(max_wordpieces, bool) or not isinstance(max_wordpieces, int) \
                or max_wordpieces < 1:
            raise ValueError(f"max_wordpieces must be a positive int, got {max_wordpieces!r}")
        self._torch = _load_torch()
        if self._torch is None:
            raise RuntimeError(
                "the MiniLM embedder needs torch; install it or point "
                "TMT_TORCH_SITE at the offline CPU build"
            )
        self.model_dir = find_model_dir(model_dir)
        self.max_wordpieces = int(max_wordpieces)
        self._tokenizer = load_tokenizer(self.model_dir)
        config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.n_layers = int(config["num_hidden_layers"])
        self.n_heads = int(config["num_attention_heads"])
        self.hidden = int(config["hidden_size"])
        if self.hidden != EMBEDDING_DIM:
            raise ValueError(
                f"snapshot hidden size {self.hidden} != locked {EMBEDDING_DIM}"
            )
        self._weights = load_safetensors(self.model_dir / "model.safetensors", self._torch)
        self._cls_id = int(self._tokenizer.vocab.get("[CLS]", 101))
        self._sep_id = int(self._tokenizer.vocab.get("[SEP]", 102))

    # -- tokenization -----------------------------------------------------
    def wordpiece_ids(self, text: str) -> list[int]:
        """Content wordpiece ids of ``text``; raises above the locked cap."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        ids = list(self._tokenizer.encode(text))
        if len(ids) > self.max_wordpieces:
            raise EmbedderInputTooLong(
                f"embedder input has {len(ids)} wordpieces > {self.max_wordpieces} "
                f"(the D2 cap): {text[:60]!r}{'...' if len(text) > 60 else ''}"
            )
        return ids

    # -- forward ----------------------------------------------------------
    def _linear(self, x, name: str):
        weight = self._weights[f"{name}.weight"]
        bias = self._weights.get(f"{name}.bias")
        out = x @ weight.transpose(0, 1)
        return out if bias is None else out + bias

    def _layer_norm(self, x, name: str):
        torch = self._torch
        return torch.nn.functional.layer_norm(
            x,
            (x.shape[-1],),
            self._weights[f"{name}.weight"],
            self._weights[f"{name}.bias"],
            LAYER_NORM_EPS,
        )

    def _attention(self, x, prefix: str):
        torch = self._torch
        n_tokens = x.shape[0]
        head_dim = self.hidden // self.n_heads
        q = self._linear(x, f"{prefix}.attention.self.query")
        k = self._linear(x, f"{prefix}.attention.self.key")
        v = self._linear(x, f"{prefix}.attention.self.value")
        shape = (n_tokens, self.n_heads, head_dim)
        q = q.reshape(shape).transpose(0, 1)  # (heads, tokens, head_dim)
        k = k.reshape(shape).transpose(0, 1)
        v = v.reshape(shape).transpose(0, 1)
        scores = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)
        probs = torch.softmax(scores, dim=-1)
        att = (probs @ v).transpose(0, 1).reshape(n_tokens, self.hidden)
        return self._linear(att, f"{prefix}.attention.output.dense")

    def _forward(self, ids: list[int]):
        torch = self._torch
        weights = self._weights
        n_tokens = len(ids)
        index = torch.tensor(ids, dtype=torch.long)
        x = weights["embeddings.word_embeddings.weight"][index]
        x = x + weights["embeddings.position_embeddings.weight"][:n_tokens]
        x = x + weights["embeddings.token_type_embeddings.weight"][0]
        x = self._layer_norm(x, "embeddings.LayerNorm")
        for layer in range(self.n_layers):
            prefix = f"encoder.layer.{layer}"
            x = self._layer_norm(x + self._attention(x, prefix), f"{prefix}.attention.output.LayerNorm")
            hidden = torch.nn.functional.gelu(self._linear(x, f"{prefix}.intermediate.dense"))
            x = self._layer_norm(x + self._linear(hidden, f"{prefix}.output.dense"),
                                 f"{prefix}.output.LayerNorm")
        return x

    # -- public -----------------------------------------------------------
    def encode(self, text: str) -> list[float]:
        """L2-normalised 384-d mean-pooled embedding of ``text`` (unit norm)."""
        content = self.wordpiece_ids(text)
        ids = [self._cls_id, *content, self._sep_id]
        with self._torch.no_grad():
            hidden = self._forward(ids)
        pooled = hidden.mean(dim=0).to(self._torch.float32)
        pooled = pooled / pooled.norm().clamp_min(1e-12)
        return [float(value) for value in pooled.tolist()]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"{type(self).__name__}(model_dir={str(self.model_dir)!r}, "
                f"encoder_version_hash={self.encoder_version_hash!r})")
