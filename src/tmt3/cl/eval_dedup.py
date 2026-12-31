"""Stage-local scalar CE cache for repeated read-only proto evaluation."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


_INHERIT = object()


class StageEvalCache:
    """Scalar CE values shared only by callers for one eval checkpoint."""

    def __init__(self, *, route_prefix_len: int | None = None) -> None:
        self.route_prefix_len = route_prefix_len
        self._slice_ce: dict[tuple[Any, ...], float] = {}
        self._span_ce: dict[tuple[Any, ...], float] = {}
        self.slice_hits = 0
        self.slice_misses = 0
        self.span_hits = 0
        self.span_misses = 0
        self.fw_probe_reuses = 0

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(bytes(data)).hexdigest()

    @staticmethod
    def _active(stack, model, adapter) -> int | None:
        router = getattr(stack, "router", None)
        if (not bool(getattr(router, "is_proto", False))
                or int(stack.config.top_k) != 1 or bool(model.training)
                or getattr(adapter, "retrieval", None) is not None):
            return None
        idx = getattr(router, "_proto_idx", None)
        if idx is None or getattr(idx, "numel", lambda: 0)() != 1:
            return None
        return int(idx.reshape(-1)[0].item())

    def _prefix(self, override):
        # Explicit None selects the legacy namespace even on a prefixed cache.
        return self.route_prefix_len if override is _INHERIT else override

    def _slice_key(self, slot, data, block, amp, route_prefix_len):
        return ("slice_ce", int(slot), self._digest(data), len(data), int(block),
                bool(amp), self._prefix(route_prefix_len))

    def _span_key(self, slot, prefix, span, block, amp, route_prefix_len):
        return ("span_ce", slot, self._digest(prefix), len(prefix), self._digest(span),
                len(span), int(block), bool(amp), self._prefix(route_prefix_len))

    def get_slice_ce(
        self, stack, model, adapter, data: bytes,
        *, route_prefix_len=_INHERIT,
    ) -> float | None:
        slot = self._active(stack, model, adapter)
        block = getattr(adapter, "block", None)
        amp = getattr(adapter, "amp", None)
        if slot is None or len(data) < 2 or block is None or amp is None:
            return None
        key = self._slice_key(slot, data, block, amp, route_prefix_len)
        if key in self._slice_ce:
            self.slice_hits += 1
            return self._slice_ce[key]
        self.slice_misses += 1
        return None

    def store_slice_ce(
        self, stack, model, adapter, data: bytes, nll: float,
        *, route_prefix_len=_INHERIT,
    ) -> None:
        slot = self._active(stack, model, adapter)
        block = getattr(adapter, "block", None)
        amp = getattr(adapter, "amp", None)
        if (slot is not None and len(data) >= 2 and block is not None and amp is not None
                and math.isfinite(float(nll))):
            self._slice_ce[self._slice_key(slot, data, block, amp, route_prefix_len)] = float(nll)

    def get_span_ce(
        self, stack, model, adapter, prefix: bytes, span: bytes,
        *, route_prefix_len=_INHERIT,
    ) -> float | None:
        slot = self._active(stack, model, adapter)
        block = getattr(adapter, "block", None)
        amp = getattr(adapter, "amp", None)
        if slot is None or block is None or amp is None:
            return None
        key = self._span_key(slot, prefix, span, block, amp, route_prefix_len)
        if key in self._span_ce:
            self.span_hits += 1
            return self._span_ce[key]
        self.span_misses += 1
        return None

    def store_span_ce(
        self, stack, model, adapter, prefix: bytes, span: bytes, nll: float,
        *, route_prefix_len=_INHERIT,
    ) -> None:
        slot = self._active(stack, model, adapter)
        block = getattr(adapter, "block", None)
        amp = getattr(adapter, "amp", None)
        if slot is not None and block is not None and amp is not None and math.isfinite(float(nll)):
            key = self._span_key(slot, prefix, span, block, amp, route_prefix_len)
            self._span_ce[key] = float(nll)


class StageCECacheAdapter:
    """ArmLogprobs-compatible wrapper that records only scalar CE results."""

    def __init__(self, base, cache: StageEvalCache, stack, model) -> None:
        self.base = base
        self.cache = cache
        self.stack = stack
        self.model = model

    def __getattr__(self, name: str):
        return getattr(self.base, name)

    def logprobs(
        self, data: bytes, *, query: str | bytes | None = None,
        prefix: bytes | None = None,
    ):
        lp = self.base.logprobs(data, query=query, prefix=prefix)
        raw = bytes(data)
        if (prefix is None and getattr(self.base, "retrieval", None) is None and len(raw) >= 2
                and StageEvalCache._active(self.stack, self.model, self.base) is not None):
            targets = np.frombuffer(raw, dtype=np.uint8)[1:]
            vals = lp[np.arange(1, len(raw)), targets]
            if np.isfinite(vals).all():
                nll = float(-vals.mean())
                self.cache.store_slice_ce(self.stack, self.model, self.base, raw, nll)
        return lp

    def score_span_ce(self, prefix: bytes, span: bytes, *args, **kwargs) -> float:
        hit = self.cache.get_span_ce(self.stack, self.model, self.base, prefix, span)
        if hit is not None:
            return hit
        nll = float(self.base.score_span_ce(prefix, span, *args, **kwargs))
        self.cache.store_span_ce(self.stack, self.model, self.base, prefix, span, nll)
        return nll
