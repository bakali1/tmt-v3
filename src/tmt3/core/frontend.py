"""Token front-end (frozen interface; filled in Phase 2 Wave 1).

Tokenization is itself a bake-off question (unified plan §0.3): the arms run
byte-level (vocab 256) first so every arm is matched on bytes; BPE-8k is the
tokenization arm.
"""

from __future__ import annotations

VOCAB_SIZES = {"byte": 256, "bpe8k": 8000}


class FrontEnd:
    """Embedding table + tokenizer seam, tied to the output head."""

    def __init__(self, kind: str = "byte", d_model: int = 640) -> None:
        raise NotImplementedError

    def embed(self, ids):
        raise NotImplementedError

    def vocab_size(self) -> int:
        raise NotImplementedError


def byte_encode(text: str) -> list[int]:
    raise NotImplementedError
