"""Token front-end: byte embedding (vocab 256) tied to the lm head.

Reference: unified plan §4.0/§4.1 - ``tokens -> embed -> 12 layers -> RMSNorm ->
lm_head`` with tied embeddings. Tokenization is itself a bake-off question
(§0.3): the byte arm (vocab 256) runs first so every arm is matched on bytes;
BPE-8k is the tokenization arm and plugs into the same seam.

torch is an optional dependency: :func:`byte_encode` / :func:`byte_decode` work
without it, while :class:`FrontEnd` needs torch (imported from
``$TMT_TORCH_SITE`` when not installed).
"""

from __future__ import annotations

import os
import sys
from typing import Any

VOCAB_SIZES = {"byte": 256, "bpe8k": 8000}


def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch  # noqa: F401  (re-imported below for the return value)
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


#: The torch module (or None). Tests may monkeypatch this to simulate absence.
torch = _load_torch()


def byte_encode(text: str) -> list[int]:
    """UTF-8 bytes of ``text`` as ids in 0..255 (the byte arm's tokenizer).

    Round-trips through :func:`byte_decode` for every string, including
    non-ASCII text and NUL bytes.
    """
    return list(str(text).encode("utf-8"))


def byte_decode(ids) -> str:
    """Inverse of :func:`byte_encode` (every id must be in 0..255)."""
    return bytes(int(i) for i in ids).decode("utf-8")


class _MissingTorch:
    """Stand-in FrontEnd when torch is not installed: a clean, early error."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "the FrontEnd needs torch; install it or point TMT_TORCH_SITE at the "
            "offline CPU build. byte_encode/byte_decode work without it."
        )


if torch is not None:

    class FrontEnd(torch.nn.Module):
        """Embedding table + tokenizer seam, tied to the output head.

        ``kind`` selects the vocabulary (``byte`` = 256, ``bpe8k`` = 8000). The
        embedding and the lm head share one Parameter (same storage), so the
        model can never drift into untied input/output spaces.

        The BPE seam is a duck-typed tokenizer: any object with
        ``encode(text) -> list[int]`` and ``decode(ids) -> str`` (e.g. a
        tiktoken/huggingface tokenizer wrapper). Without one, a ``bpe8k``
        front-end still exposes :meth:`embed` / :meth:`vocab_size` but
        :meth:`encode` raises rather than guess a tokenization.
        """

        def __init__(
            self,
            kind: str = "byte",
            d_model: int = 640,
            tokenizer: Any = None,
        ) -> None:
            super().__init__()
            if kind not in VOCAB_SIZES:
                raise ValueError(
                    f"unknown front-end kind {kind!r}; expected one of {tuple(VOCAB_SIZES)}"
                )
            if int(d_model) <= 0:
                raise ValueError(f"d_model must be positive, got {d_model}")
            self.kind = kind
            self.d_model = int(d_model)
            #: Everything below this module is an ordinary learned weight (§4.4).
            self.param_role = "weight"
            self.tokenizer = tokenizer
            self.embedding = torch.nn.Embedding(VOCAB_SIZES[kind], self.d_model)
            self.head = torch.nn.Linear(self.d_model, VOCAB_SIZES[kind], bias=False)
            # Tied weights: one Parameter object (and one storage) for both.
            self.head.weight = self.embedding.weight

        def embed(self, ids):
            """Token ids -> ``[..., seq, d_model]`` embeddings."""
            return self.embedding(ids)

        def logits(self, hidden):
            """``[..., seq, d_model]`` hidden states -> vocabulary logits (tied)."""
            if (
                not getattr(self.head, "_forward_hooks", None)
                and hidden.is_cuda
                and hidden.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and torch.is_grad_enabled()
                and (hidden.requires_grad or self.embedding.weight.requires_grad)
            ):
                try:
                    from tmt3.core import _triton_tmt0
                    if _triton_tmt0.triton_available():
                        return _triton_tmt0.FusedLinearNN.apply(
                            hidden, self.embedding.weight
                        )
                except Exception:  # noqa: BLE001, S110
                    pass
            return self.head(hidden)

        def vocab_size(self) -> int:
            return int(self.embedding.num_embeddings)

        def encode(self, text: str) -> list[int]:
            """Text -> ids through the selected tokenizer seam."""
            if self.kind == "byte":
                return byte_encode(text)
            if self.tokenizer is None:
                raise RuntimeError(
                    "the bpe8k front-end needs a tokenizer (an object with "
                    "encode(text) and decode(ids)); pass tokenizer=... or use "
                    "kind='byte'"
                )
            return [int(i) for i in self.tokenizer.encode(text)]

        def decode(self, ids) -> str:
            """Ids -> text (the inverse of :meth:`encode`)."""
            if self.kind == "byte":
                return byte_decode(ids)
            if self.tokenizer is None:
                raise RuntimeError(
                    "the bpe8k front-end needs a tokenizer (an object with "
                    "encode(text) and decode(ids)); pass tokenizer=..."
                )
            return str(self.tokenizer.decode([int(i) for i in ids]))

else:  # pragma: no cover - exercised only where torch is not installed
    FrontEnd = _MissingTorch
