"""Primary CE/bpb ruler, synthetic-fact scoring, generation recall and derived metrics.

Primary ruler
-------------
Teacher-forced CE/bpb +/- SE through :mod:`tmt3.eval.ce_ruler` with an
``ArmLogprobs`` adapter that mirrors ``tools/run_phase3.py`` (chunked cached
window-layer forward).  Eval blobs are bounded deterministically (default
120,000 bytes per domain blob, overridable with ``--max-eval-bytes``), and the
overlap guard always receives the full training byte corpus while the order-8
baseline gets a bounded deterministic 1 MiB sample labelled as such.

A4 retrieval injection
----------------------
When ``ArmLogprobs`` carries a :class:`~tmt3.cl.retrieval.RetrievalIndex`, a
retrieval query (default: the first 512 bytes of the scored slice; explicit
``query=`` for synthetic prompts) produces a <= 512-byte prefix that is fed to
the model before the scored bytes.  The scored bytes retain their exact
teacher-forcing alignment; only the left context changes.

Synthetic facts
---------------
``synth_fact_eval`` queries are scored as teacher-forced CE over the gold
bytes given ``prompt + " "`` as context, broken down by query kind
(``exact_span`` / ``generation``) and card domain (T1/T2/T3).  Optional greedy
generation recall uses the serving decode path
(:func:`tmt3.core.decode.serving_prefill` / ``serving_step``).

Derived metrics
---------------
``ACQUIRE_i``, ``RETAIN_i``, ``NO_REGRESSION`` and ``BWT`` are computed from
the raw per-stage measurements by :func:`compute_derived_metrics`.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import warnings

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.train import pretrain

LN2 = math.log(2.0)
DEFAULT_MAX_EVAL_BYTES = 120_000
DEFAULT_N_SLICES = 3
DEFAULT_SLICE_BYTES = 20_000
NGRAM_TRAIN_BYTES = 1_048_576
STAGE_LABELS = ("T0", "after_T1", "after_T2", "after_T3")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def bpb_from_nats(nats_per_byte: float) -> float:
    return float(nats_per_byte) / LN2


def bounded_blob(raw: bytes | bytearray | memoryview, max_eval_bytes: int | None) -> bytes:
    """Deterministically bound a domain eval blob to ``max_eval_bytes`` bytes."""
    data = bytes(raw)
    if max_eval_bytes is None:
        return data
    limit = int(max_eval_bytes)
    if limit <= 0:
        raise ValueError(f"max_eval_bytes must be positive, got {max_eval_bytes!r}")
    return data[:limit]


def corpus_sample_bytes(data: bytes, limit_bytes: int = NGRAM_TRAIN_BYTES) -> bytes:
    """Bounded deterministic sample of the training bytes for order-8 only."""
    data = bytes(data)
    limit = max(0, int(limit_bytes))
    return data[: min(limit, len(data))]


# ---------------------------------------------------------------------------
# ArmLogprobs protocol adapter (cached window forward, optional A4 prefix)
# ---------------------------------------------------------------------------
class ArmLogprobs:
    """CE-ruler model protocol over a trained (or LoRA-adapted) ArmModel."""

    def __init__(
        self,
        model,
        *,
        block: int,
        device,
        amp: bool = False,
        vocab: int = 256,
        retrieval=None,
        retrieval_query_bytes: int = 512,
        compile: bool = False,
        compile_kwargs: Mapping[str, Any] | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model = model
        self.block = int(block)
        self.device = device
        self.amp = bool(amp)
        self.vocab = int(vocab)
        self.retrieval = retrieval
        self.retrieval_query_bytes = int(retrieval_query_bytes)
        self.compile = bool(compile)
        self.compile_kwargs = dict(compile_kwargs or {})
        self.batch_size = None if batch_size is None else max(1, int(batch_size))
        self._compiled_forward: Any = None
        self._compile_attempted: bool = False
        self._compile_active: bool = False
        self._compile_fallback_reason: str | None = None
        self._caches: list[Any] = []
        # The CL evaluator reuses one adapter while visiting the same eval
        # slices at each stage. Keep only prepared byte-id tensors here: model
        # activations and KV caches remain stage-local and are always rebuilt.
        # Account for both the immutable key and the int64 tensor, and bound
        # retained host/device memory so unusually large inputs bypass caching.
        self._token_tensors: OrderedDict[bytes, Any] = OrderedDict()
        self._token_tensor_bytes = 0
        self._token_tensor_cache_limit = 8 * 1024 * 1024
        self._token_tensor_cache_hits = 0

    def _token_tensor(self, data: bytes):
        """Return reusable device token IDs for an immutable eval input."""
        torch = pretrain.torch
        tensor = self._token_tensors.get(data)
        if tensor is not None:
            self._token_tensors.move_to_end(data)
            self._token_tensor_cache_hits += 1
            return tensor

        # A full input tensor is transferred once, then sliced for each
        # forward block. This avoids repeating uint8->int64 conversions and
        # host-to-device copies for every block and every repeated stage.
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        tensor = torch.from_numpy(arr).to(self.device)
        size = len(data) + arr.nbytes
        if size <= self._token_tensor_cache_limit:
            while (
                self._token_tensors
                and self._token_tensor_bytes + size > self._token_tensor_cache_limit
            ):
                old_data, old_tensor = self._token_tensors.popitem(last=False)
                self._token_tensor_bytes -= (
                    len(old_data) + old_tensor.numel() * old_tensor.element_size()
                )
            self._token_tensors[data] = tensor
            self._token_tensor_bytes += size
        return tensor

    def _forward_with_caches(self, ids, caches):
        model = self.model
        x = model.frontend.embed(ids)
        new_caches = []
        for index, (holder, norm, mlp_norm, mlp) in enumerate(
            zip(model.blocks, model.norms, model.mlp_norms, model.mlps)
        ):
            if holder.kind != "window":
                raise ValueError(
                    "cached eval is exact for window layers only; got "
                    f"{holder.kind!r} at layer {index}"
                )
            out, next_cache = holder.block.forward(norm(x), caches[index])
            new_caches.append(next_cache)
            x = x + out
            x = x + mlp(mlp_norm(x))
        return model.frontend.logits(model.final_norm(x)), new_caches

    @staticmethod
    def _is_compile_error(exc: BaseException) -> bool:
        """True for lazy torch.compile / Dynamo / Inductor backend failures."""
        name = type(exc).__name__
        mod = type(exc).__module__ or ""
        if name == "BackendCompilerFailed":
            return True
        if mod.startswith(("torch._dynamo", "torch._inductor", "torch._functorch")):
            return True
        torch = pretrain.torch
        if torch is not None:
            dynamo = getattr(torch, "_dynamo", None)
            exc_mod = getattr(dynamo, "exc", None) if dynamo is not None else None
            bcf = getattr(exc_mod, "BackendCompilerFailed", None) if exc_mod is not None else None
            if bcf is not None and isinstance(exc, bcf):
                return True
        return False

    def _get_forward_fn(self):
        """Return optional compiled forward with clean eager fallback."""
        if not self._compile_attempted:
            self._compile_attempted = True
            torch = pretrain.torch
            if (
                self.compile
                and torch is not None
                and hasattr(torch, "compile")
                and getattr(self.device, "type", "cpu") != "cpu"
            ):
                try:
                    # Default to dynamic=True so tail blocks and variable eval
                    # batch sizes avoid repeated Dynamo recompilations.
                    kwargs = {"dynamic": True, **self.compile_kwargs}
                    self._compiled_forward = torch.compile(
                        self._forward_with_caches, **kwargs
                    )
                    self._compile_active = True
                except Exception as exc:  # noqa: BLE001 - clean eager fallback
                    self._compiled_forward = None
                    self._compile_active = False
                    self._compile_fallback_reason = repr(exc)
            elif self.compile and getattr(self.device, "type", "cpu") == "cpu":
                self._compile_fallback_reason = "cpu_eager_fallback"
            elif self.compile:
                self._compile_fallback_reason = "torch_compile_unavailable"
        return self._compiled_forward if self._compiled_forward is not None else self._forward_with_caches

    def _forward(self, ids):
        fn = self._get_forward_fn()
        if self._compiled_forward is not None and fn is self._compiled_forward:
            try:
                logits, self._caches = fn(ids, self._caches)
                return logits
            except Exception as exc:  # noqa: BLE001 - clean eager fallback
                if not self._is_compile_error(exc):
                    raise
                self._compiled_forward = None
                self._compile_active = False
                self._compile_fallback_reason = repr(exc)
                warnings.warn(
                    f"ArmLogprobs compiled forward failed; falling back to eager: {exc!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        logits, self._caches = self._forward_with_caches(ids, self._caches)
        return logits

    def _resolve_combined(
        self,
        data: bytes,
        *,
        query: str | bytes | None = None,
        prefix: bytes | None = None,
    ) -> tuple[bytes, bytes]:
        raw = bytes(data)
        if prefix is None:
            resolved_prefix = b""
            if self.retrieval is not None:
                q = query if query is not None else raw[: self.retrieval_query_bytes]
                resolved_prefix = self.retrieval.prefix_for(q).prefix_bytes
        else:
            resolved_prefix = bytes(prefix)
            if self.retrieval is not None:
                q = query if query is not None else raw[: self.retrieval_query_bytes]
                resolved_prefix = self.retrieval.prefix_for(q).prefix_bytes + resolved_prefix
        return resolved_prefix, resolved_prefix + raw

    def _pad_token_batch(self, combined_list: Sequence[bytes]):
        """Pack variable-length byte sequences into one right-padded device tensor."""
        torch = pretrain.torch
        lengths = [len(c) for c in combined_list]
        max_len = max(lengths) if lengths else 0
        bsz = len(combined_list)
        if bsz == 1:
            return self._token_tensor(combined_list[0])[None], lengths, max_len
        arr = np.zeros((bsz, max_len), dtype=np.int64)
        for i, c in enumerate(combined_list):
            if c:
                arr[i, : len(c)] = np.frombuffer(c, dtype=np.uint8)
        return torch.from_numpy(arr).to(self.device), lengths, max_len

    def _logprobs_combined(self, combined: bytes) -> np.ndarray:
        torch = pretrain.torch
        if torch is None:  # pragma: no cover - callers gate on torch first
            raise RuntimeError("external eval needs torch")
        n = len(combined)
        if n == 0:
            return np.full((0, self.vocab), -np.inf, dtype=np.float64)
        # Keep per-block log_softmax on-device and transfer once at the end.
        out_t = torch.full(
            (n, self.vocab),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )
        self._caches = [None] * len(self.model.blocks)
        carry = None
        token_ids = self._token_tensor(combined)
        for start in range(0, n, self.block):
            stop = min(start + self.block, n)
            ids = token_ids[start:stop][None]
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.amp,
            ):
                logits = self._forward(ids)
            logp = torch.log_softmax(logits[0].float(), dim=-1)
            if carry is not None:
                out_t[start] = carry
            if stop - start > 1:
                out_t[start + 1 : stop] = logp[: stop - start - 1]
            carry = logp[-1]
        out = out_t.cpu().numpy().astype(np.float64, copy=False)
        out[0] = -math.log(self.vocab)  # row 0 is never scored by the ruler
        return out

    def _eval_batch_safety(self) -> tuple[bool, str]:
        """Return ``(safe_for_cross_doc_batching, reason)`` for the attached model.

        Cross-document batching and length-sorting are only mathematically
        identical to ``B=1`` when routing is invariant to document grouping
        and ordering:
        - dense/base models or plain LoRA (no attached ``moe`` ExpertStack),
        - ``ExpertStack`` with ``routing='proto'`` and an explicitly pinned
          single-slot ``_proto_idx`` (``_proto_idx_pinned=True`` and ``[1, 1]``), or
        - dropless, no-warmup non-proto ``ExpertStack`` with a single expert or
          an explicit single-slot ``_label_policy``.
        """
        moe = getattr(self.model, "moe", None)
        if moe is None:
            return True, "no_moe"
        router = getattr(moe, "router", None)
        if router is None:
            return True, "no_router"
        cfg = getattr(router, "config", None)
        if bool(getattr(router, "is_proto", False)):
            idx = getattr(router, "_proto_idx", None)
            pinned = bool(getattr(router, "_proto_idx_pinned", False))
            if (
                pinned
                and idx is not None
                and hasattr(idx, "shape")
                and int(idx.shape[0]) == 1
            ):
                return True, "proto_pinned_slot"
            return False, "proto_unpinned_or_per_doc"
        if cfg is not None:
            if getattr(cfg, "capacity_factor", None) is not None:
                return False, "capacity_limited"
            if int(getattr(cfg, "warmup_steps", 0) or 0) > 0:
                return False, "warmup_round_robin"
        if int(getattr(moe, "n_experts", 1) or 1) <= 1:
            return True, "single_expert"
        if getattr(moe, "_label_policy", None) is not None:
            return True, "label_policy_pinned"
        return False, "unpinned_non_proto_moe"

    def _per_doc_proto_routes(self, n_items: int):
        """Return ``(router, saved_idx, saved_pinned, mode)`` for unpinned multi-doc proto eval.

        ``mode`` is:
        - ``'slice'`` when a precomputed per-doc ``[N, 1]`` tensor matches ``n_items``
          (each doc gets ``saved_idx[orig_idx:orig_idx+1]`` without length-sorting),
        - ``'clear'`` when a stale unpinned singleton ``[1, 1]`` is present with
          ``n_items > 1`` (cleared per batch so docs do not inherit a stale slot),
        - ``None`` otherwise (leave ``router._proto_idx`` untouched).
        """
        moe = getattr(self.model, "moe", None)
        router = getattr(moe, "router", None) if moe is not None else None
        if router is None or not bool(getattr(router, "is_proto", False)):
            return None, None, False, None
        idx = getattr(router, "_proto_idx", None)
        pinned = bool(getattr(router, "_proto_idx_pinned", False))
        if not pinned and idx is not None and hasattr(idx, "shape") and n_items > 1:
            if int(idx.shape[0]) == n_items:
                return router, idx, pinned, "slice"
            if int(idx.shape[0]) == 1:
                return router, idx, pinned, "clear"
        return None, None, False, None

    def logprobs_batch(
        self,
        items: Sequence[bytes],
        *,
        queries: Sequence[str | bytes | None] | None = None,
        prefixes: Sequence[bytes | None] | None = None,
        batch_size: int | None = None,
    ) -> list[np.ndarray]:
        """Batched teacher-forced log-probabilities with exact A4 prefix semantics."""
        torch = pretrain.torch
        if torch is None:  # pragma: no cover - callers gate on torch first
            raise RuntimeError("external eval needs torch")
        n_items = len(items)
        if n_items == 0:
            return []
        if queries is not None and len(queries) != n_items:
            raise ValueError("queries length must match items length")
        if prefixes is not None and len(prefixes) != n_items:
            raise ValueError("prefixes length must match items length")

        resolved: list[tuple[bytes, bytes]] = []
        for idx, data in enumerate(items):
            q = None if queries is None else queries[idx]
            p = None if prefixes is None else prefixes[idx]
            resolved.append(self._resolve_combined(data, query=q, prefix=p))

        safe_batch, _reason = self._eval_batch_safety()
        per_doc_router, saved_proto_idx, saved_proto_pinned, proto_mode = (
            (None, None, False, None) if safe_batch else self._per_doc_proto_routes(n_items)
        )
        if safe_batch:
            order = sorted(range(n_items), key=lambda i: len(resolved[i][1]))
            eff_bsz = batch_size if batch_size is not None else self.batch_size
            if eff_bsz is None:
                eff_bsz = n_items if n_items <= 32 else 32
            eff_bsz = max(1, int(eff_bsz))
        else:
            # Preserve original document order and run B=1 so per-document
            # routes, capacity limits, warmup round-robin, and unpinned proto
            # state never misalign or cross-contaminate across documents.
            order = list(range(n_items))
            eff_bsz = 1

        results: list[np.ndarray | None] = [None] * n_items
        try:
            if per_doc_router is not None and proto_mode == "clear":
                per_doc_router._proto_idx = None
                per_doc_router._proto_idx_pinned = False
            for b_start in range(0, n_items, eff_bsz):
                chunk_idxs = order[b_start : b_start + eff_bsz]
                comb_chunk = [resolved[i][1] for i in chunk_idxs]
                if len(comb_chunk) == 1:
                    orig_idx = chunk_idxs[0]
                    pref, _comb = resolved[orig_idx]
                    if per_doc_router is not None and proto_mode == "slice" and saved_proto_idx is not None:
                        per_doc_router._proto_idx = saved_proto_idx[orig_idx : orig_idx + 1]
                        per_doc_router._proto_idx_pinned = False
                    full = self._logprobs_combined(comb_chunk[0])
                    results[orig_idx] = full[len(pref) :] if pref else full
                    continue

                token_ids, lengths, max_len = self._pad_token_batch(comb_chunk)
                bsz = len(comb_chunk)
                if max_len == 0:
                    for orig_idx in chunk_idxs:
                        results[orig_idx] = np.full((0, self.vocab), -np.inf, dtype=np.float64)
                    continue
                out_t = torch.full(
                    (bsz, max_len, self.vocab),
                    float("-inf"),
                    dtype=torch.float32,
                    device=self.device,
                )
                self._caches = [None] * len(self.model.blocks)
                carry = None
                for start in range(0, max_len, self.block):
                    stop = min(start + self.block, max_len)
                    ids = token_ids[:, start:stop]
                    with torch.no_grad(), torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=self.amp,
                    ):
                        logits = self._forward(ids)
                    logp = torch.log_softmax(logits.float(), dim=-1)
                    if carry is not None:
                        out_t[:, start] = carry
                    if stop - start > 1:
                        out_t[:, start + 1 : stop] = logp[:, : stop - start - 1]
                    carry = logp[:, -1]
                # Single device->host transfer per batch.
                out_np = out_t.cpu().numpy().astype(np.float64, copy=False)
                for row, orig_idx in enumerate(chunk_idxs):
                    pref, comb = resolved[orig_idx]
                    length = len(comb)
                    arr = out_np[row, :length].copy() if length > 0 else np.full((0, self.vocab), -np.inf, dtype=np.float64)
                    if length > 0:
                        arr[0] = -math.log(self.vocab)
                    results[orig_idx] = arr[len(pref) :] if pref else arr
        finally:
            if per_doc_router is not None:
                per_doc_router._proto_idx = saved_proto_idx
                per_doc_router._proto_idx_pinned = saved_proto_pinned
        return [r for r in results if r is not None]

    def slice_nll_batch(
        self,
        items: Sequence[bytes],
        *,
        queries: Sequence[str | bytes | None] | None = None,
        prefixes: Sequence[bytes | None] | None = None,
        start_offsets: Sequence[int] | None = None,
        batch_size: int | None = None,
    ) -> list[float]:
        """Direct on-device batched teacher-forced NLL (nats/byte).

        Avoids materializing ``(N, vocab)`` CPU arrays and eliminates per-block
        ``.cpu().numpy()`` syncs by gathering target-byte log-probabilities and
        accumulating in float64 on-device, transferring once per batch.
        """
        torch = pretrain.torch
        if torch is None:  # pragma: no cover - callers gate on torch first
            raise RuntimeError("external eval needs torch")
        n_items = len(items)
        if n_items == 0:
            return []
        if queries is not None and len(queries) != n_items:
            raise ValueError("queries length must match items length")
        if prefixes is not None and len(prefixes) != n_items:
            raise ValueError("prefixes length must match items length")
        if start_offsets is not None and len(start_offsets) != n_items:
            raise ValueError("start_offsets length must match items length")

        resolved: list[tuple[int, bytes]] = []
        for idx, data in enumerate(items):
            q = None if queries is None else queries[idx]
            p = None if prefixes is None else prefixes[idx]
            ret_prefix, comb = self._resolve_combined(data, query=q, prefix=p)
            rel_start = 0 if start_offsets is None else int(start_offsets[idx])
            eff_start = len(ret_prefix) + rel_start
            if eff_start < 0 or eff_start >= len(comb):
                raise ValueError(
                    f"item {idx}: scored start offset {eff_start} out of range for length {len(comb)}"
                )
            resolved.append((eff_start, comb))

        safe_batch, _reason = self._eval_batch_safety()
        per_doc_router, saved_proto_idx, saved_proto_pinned, proto_mode = (
            (None, None, False, None) if safe_batch else self._per_doc_proto_routes(n_items)
        )
        if safe_batch:
            order = sorted(range(n_items), key=lambda i: len(resolved[i][1]))
            eff_bsz = batch_size if batch_size is not None else self.batch_size
            if eff_bsz is None:
                eff_bsz = n_items if n_items <= 32 else 32
            eff_bsz = max(1, int(eff_bsz))
        else:
            # Preserve original document order and run B=1 so per-document
            # routes, capacity limits, warmup round-robin, and unpinned proto
            # state never misalign or cross-contaminate across documents.
            order = list(range(n_items))
            eff_bsz = 1

        results: list[float] = [0.0] * n_items
        row0_lp = -math.log(self.vocab)
        zero_f64 = torch.zeros((), dtype=torch.float64, device=self.device)
        true_bool = torch.ones((), dtype=torch.bool, device=self.device)

        try:
            if per_doc_router is not None and proto_mode == "clear":
                per_doc_router._proto_idx = None
                per_doc_router._proto_idx_pinned = False
            for b_start in range(0, n_items, eff_bsz):
                chunk_idxs = order[b_start : b_start + eff_bsz]
                if per_doc_router is not None and proto_mode == "slice" and saved_proto_idx is not None:
                    orig_idx = chunk_idxs[0]
                    per_doc_router._proto_idx = saved_proto_idx[orig_idx : orig_idx + 1]
                    per_doc_router._proto_idx_pinned = False
                comb_chunk = [resolved[i][1] for i in chunk_idxs]
                eff_starts_list = [resolved[i][0] for i in chunk_idxs]
                token_ids, lengths_list, max_len = self._pad_token_batch(comb_chunk)
                bsz = len(comb_chunk)

                lengths_t = torch.tensor(lengths_list, dtype=torch.long, device=self.device)
                starts_t = torch.tensor(eff_starts_list, dtype=torch.long, device=self.device)
                nll_sum = torch.zeros((bsz,), dtype=torch.float64, device=self.device)
                all_finite = torch.ones((bsz,), dtype=torch.bool, device=self.device)

                self._caches = [None] * len(self.model.blocks)
                carry = None
                for start in range(0, max_len, self.block):
                    stop = min(start + self.block, max_len)
                    ids = token_ids[:, start:stop]
                    with torch.no_grad(), torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=self.amp,
                    ):
                        logits = self._forward(ids)
                    logp = torch.log_softmax(logits.float(), dim=-1)
                    if start == 0:
                        mask0 = (starts_t == 0) & (lengths_t > 0)
                        nll_sum = nll_sum - torch.where(
                            mask0,
                            torch.full((bsz,), row0_lp, dtype=torch.float64, device=self.device),
                            zero_f64,
                        )
                    elif carry is not None:
                        c_targets = token_ids[:, start : start + 1]
                        c_lp = carry.gather(-1, c_targets).squeeze(-1)
                        c_mask = (start >= starts_t) & (start < lengths_t)
                        nll_sum = nll_sum - torch.where(c_mask, c_lp.double(), zero_f64)
                        all_finite = all_finite & torch.where(
                            c_mask, torch.isfinite(c_lp), true_bool
                        )
                    if stop - start > 1:
                        body_targets = token_ids[:, start + 1 : stop]
                        body_lp = logp[:, : stop - start - 1, :].gather(
                            -1, body_targets.unsqueeze(-1)
                        ).squeeze(-1)
                        pos = torch.arange(start + 1, stop, device=self.device)
                        b_mask = (pos[None, :] >= starts_t[:, None]) & (pos[None, :] < lengths_t[:, None])
                        nll_sum = nll_sum - torch.where(b_mask, body_lp.double(), zero_f64).sum(dim=1)
                        all_finite = all_finite & torch.where(
                            b_mask, torch.isfinite(body_lp), true_bool
                        ).all(dim=1)
                    if stop < max_len:
                        carry = logp[:, -1, :]

                # Single device->host sync per batch.
                sums_cpu = nll_sum.cpu().tolist()
                finite_cpu = all_finite.cpu().tolist()
                for row, orig_idx in enumerate(chunk_idxs):
                    if not finite_cpu[row]:
                        raise ValueError("non-finite log-probability while scoring a span")
                    count = lengths_list[row] - eff_starts_list[row]
                    results[orig_idx] = float(sums_cpu[row] / count)
        finally:
            if per_doc_router is not None:
                per_doc_router._proto_idx = saved_proto_idx
                per_doc_router._proto_idx_pinned = saved_proto_pinned
        return results

    def logprobs(
        self,
        data: bytes,
        *,
        query: str | bytes | None = None,
        prefix: bytes | None = None,
    ) -> np.ndarray:
        """``(len(data), vocab)`` teacher-forced log-probabilities.

        If a retrieval index is attached, a retrieval prefix is built from
        ``query`` (or from the first ``retrieval_query_bytes`` of ``data``)
        and prepended to the model input; the returned rows still align one to
        one with ``data``.
        """
        resolved_prefix, combined = self._resolve_combined(
            data, query=query, prefix=prefix
        )
        full = self._logprobs_combined(combined)
        if not resolved_prefix:
            return full
        return full[len(resolved_prefix) :]

    def score_span_ce(
        self,
        prefix: bytes,
        span: bytes,
        *,
        query: str | bytes | None = None,
    ) -> float:
        """Teacher-forced CE (nats/byte) of ``span`` given ``prefix`` context."""
        prefix = bytes(prefix)
        span = bytes(span)
        if not span:
            raise ValueError("cannot score an empty span")
        combined = prefix + span
        return self.slice_nll_batch(
            [combined],
            queries=[query],
            start_offsets=[len(prefix)],
        )[0]


# ---------------------------------------------------------------------------
# CE ruler wrapper
# ---------------------------------------------------------------------------
def _stage_cache_allowed_for_multi_doc(
    cache_adapter: Any,
    raw_adapter: ArmLogprobs | None,
    n_items: int,
) -> bool:
    """True when ``StageEvalCache`` reads/writes are safe for ``n_items`` docs.

    Multi-doc/multi-query scoring through ``ArmLogprobs`` clears any stale
    unpinned singleton ``_proto_idx`` during the forward pass and restores it
    afterward.  Bypass ``StageEvalCache`` reads and writes whenever
    ``n_items > 1`` and the attached ``ExpertStack`` router is not explicitly
    pinned (or ``_eval_batch_safety()`` reports unpinned/non-uniform routing)
    so unpinned per-doc scores can neither read stale slot-keyed cache entries
    nor pollute ``StageEvalCache`` under a stale singleton slot key.
    """
    if cache_adapter is None or raw_adapter is None:
        return False
    if getattr(raw_adapter, "retrieval", None) is not None:
        return False
    if n_items <= 1:
        return True
    safe_batch, _reason = raw_adapter._eval_batch_safety()
    if not safe_batch:
        return False
    stack = getattr(cache_adapter, "stack", None)
    router = getattr(stack, "router", None) if stack is not None else None
    if router is not None and bool(getattr(router, "is_proto", False)):
        idx = getattr(router, "_proto_idx", None)
        pinned = bool(getattr(router, "_proto_idx_pinned", False))
        if getattr(raw_adapter.model, "moe", None) is not None or hasattr(
            router, "_proto_idx_pinned"
        ):
            if not (
                pinned
                and idx is not None
                and hasattr(idx, "shape")
                and int(idx.shape[0]) == 1
            ):
                return False
    return True


def evaluate_ce_sets(
    adapter: ArmLogprobs,
    slices: Mapping[str, bytes],
    *,
    train_data: bytes | None = None,
    ngram_train: bytes | None = None,
    n_slices: int = DEFAULT_N_SLICES,
    slice_bytes: int = DEFAULT_SLICE_BYTES,
    max_eval_bytes: int | None = DEFAULT_MAX_EVAL_BYTES,
    slice_mode: str = ce_ruler.DEFAULT_SLICE_MODE,
    ruler_version: int = 2,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Score bounded held-out domain blobs through ``tmt3.eval.ce_ruler``.

    ``train_data`` is the FULL training corpus for the overlap guard;
    ``ngram_train`` is the bounded deterministic sample for the order-8
    baseline only.
    """
    ruler_version, n_slices = ce_ruler.validate_ruler_config(
        n_slices, ruler_version
    )
    mode = ce_ruler._validate_slice_mode(slice_mode)
    if ruler_version == ce_ruler.PHASE5_RULER_VERSION and mode != ce_ruler.SLICE_MODE_DISJOINT:
        raise ValueError("CE ruler v3 requires disjoint slices")
    bounded: dict[str, bytes] = {}
    bounds: dict[str, dict[str, int]] = {}
    for domain, raw in slices.items():
        raw = bytes(raw)
        blob = bounded_blob(raw, max_eval_bytes)
        need = (
            ce_ruler.min_disjoint_bytes(n_slices, slice_bytes)
            if mode == ce_ruler.SLICE_MODE_DISJOINT
            else slice_bytes + max(2, int(n_slices))
        )
        if len(blob) < need:
            raise ValueError(
                f"domain {domain!r}: bounded blob has {len(blob)} bytes; "
                f"the CE ruler needs >= {need} for {n_slices} {mode} slices "
                f"of {slice_bytes} scored bytes"
            )
        bounded[str(domain)] = blob
        bounds[str(domain)] = {
            "raw_bytes": len(raw),
            "bounded_bytes": len(blob),
            "slice_bytes": int(slice_bytes),
            "n_slices": int(n_slices),
            "scored_bytes": int(n_slices * slice_bytes),
        }
    raw_adapter: ArmLogprobs | None = None
    cache_adapter: Any = None
    if isinstance(adapter, ArmLogprobs):
        raw_adapter = adapter
    elif (
        hasattr(adapter, "base")
        and isinstance(adapter.base, ArmLogprobs)
        and hasattr(adapter, "cache")
        and hasattr(adapter, "stack")
        and hasattr(adapter, "model")
    ):
        raw_adapter = adapter.base
        cache_adapter = adapter

    if raw_adapter is not None:
        sl = ce_ruler._expand_slices(
            bounded, n_slices=n_slices, slice_bytes=slice_bytes, slice_mode=mode
        )
        ce_ruler._validate_slices(sl, ruler_version=ruler_version, n_slices=n_slices)
        ce_ruler._overlap_guard(sl, train_data, slice_mode=mode)
        baseline_train = ngram_train if ngram_train is not None else train_data
        slice_bytes_list = [ce_ruler._as_bytes(s.data) for s in sl]
        eff_bsz = (
            batch_size
            if batch_size is not None
            else (raw_adapter.batch_size if raw_adapter.batch_size is not None else 1)
        )
        slice_nlls = raw_adapter.slice_nll_batch(
            slice_bytes_list,
            start_offsets=[1] * len(sl),
            # Default B=1 preserves exact FP32 GEMM bitwise parity with
            # StageEvalCache scalar reuse in unpinned per-query diagnostics
            # (#78); pass batch_size=... or ArmLogprobs(batch_size=...) to batch.
            batch_size=eff_bsz,
        )
        use_slice_cache = _stage_cache_allowed_for_multi_doc(
            cache_adapter, raw_adapter, len(slice_bytes_list)
        )
        if use_slice_cache:
            for data, nll in zip(slice_bytes_list, slice_nlls):
                if len(data) >= 2 and math.isfinite(float(nll)):
                    cache_adapter.cache.store_slice_ce(
                        cache_adapter.stack,
                        cache_adapter.model,
                        raw_adapter,
                        data,
                        float(nll),
                    )
        per_domain_ces: dict[str, list[float]] = {}
        per_domain_ng: dict[str, list[float]] = {}
        domain_refs_by_train: dict[bytes | None, dict[str, list[tuple[str, int]]]] = {}
        n_bytes = 0
        for s, data, nll in zip(sl, slice_bytes_list, slice_nlls):
            eff_train = ce_ruler._effective_train(s, baseline_train)
            per_domain_ces.setdefault(s.domain, []).append(float(nll))
            per_domain_ng.setdefault(s.domain, []).append(
                ce_ruler._cached_ngram_nll(data, eff_train)
            )
            domain_refs_by_train.setdefault(eff_train, {}).setdefault(
                s.domain, []
            ).append((ce_ruler._sha256_hex(data), len(data)))
            n_bytes += len(data) - 1
        for eff_train, dom_refs in domain_refs_by_train.items():
            ce_ruler._record_ngram_domain_slices(dom_refs, eff_train)
        nats, se, per_domain, per_domain_se = ce_ruler._aggregate(per_domain_ces)
        ngram_baseline = {d: float(np.mean(v)) for d, v in per_domain_ng.items()}
        result = ce_ruler.CEResult(
            nats_per_byte=nats,
            se=se,
            per_domain=per_domain,
            ngram_baseline=ngram_baseline,
            per_domain_se=per_domain_se,
            previous={},
            n_slices=len(sl),
            n_bytes=n_bytes,
            slice_mode=mode,
            ruler_version=ruler_version,
        )
    else:
        result = ce_ruler.evaluate_ce(
            adapter,
            bounded,
            train_data=train_data,
            ngram_train=ngram_train,
            n_slices=n_slices,
            slice_bytes=slice_bytes,
            slice_mode=mode,
            ruler_version=ruler_version,
        )
    per_domain_bpb = {d: bpb_from_nats(v) for d, v in result.per_domain.items()}
    per_domain_se_bpb = {
        d: bpb_from_nats(v) for d, v in result.per_domain_se.items()
    }
    ngram_bpb = {d: bpb_from_nats(v) for d, v in result.ngram_baseline.items()}
    row = result.as_row()
    row["eval_max_bytes"] = max_eval_bytes
    return {
        "status": "MEASURED",
        "row": row,
        "nats_per_byte": result.nats_per_byte,
        "bpb": bpb_from_nats(result.nats_per_byte),
        "nats_per_byte_se": result.se,
        "se_bpb": bpb_from_nats(result.se),
        "se": result.se,
        "per_domain_nats_per_byte": dict(result.per_domain),
        "per_domain_se_nats_per_byte": dict(result.per_domain_se),
        "per_domain_bpb": per_domain_bpb,
        "per_domain_se_bpb": per_domain_se_bpb,
        "ngram_baseline_nats_per_byte": dict(result.ngram_baseline),
        "ngram_baseline_bpb": ngram_bpb,
        "n_slices": result.n_slices,
        "n_bytes": result.n_bytes,
        "overlap_guard": bool(train_data is not None),
        "overlap_guard_bytes": None if train_data is None else len(bytes(train_data)),
        "ngram_train_bytes": (
            None
            if ngram_train is None
            else len(bytes(ngram_train))
        ),
        "ngram_baseline_policy": (
            "deterministic bounded sample of training bytes "
            f"(min({NGRAM_TRAIN_BYTES} B, corpus)); never the full corpus"
        ),
        "bounds": bounds,
        "max_eval_bytes": max_eval_bytes,
        "eval_max_bytes": max_eval_bytes,
    }


# ---------------------------------------------------------------------------
# synthetic fact evaluation
# ---------------------------------------------------------------------------
def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(arr.size))


def _synth_group_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "n_queries": 0,
            "n_bytes": 0,
            "nats_per_byte": None,
            "bpb": None,
            "se_bpb": None,
            "fact_bpb": None,
        }
    vals = [float(r["nats_per_byte"]) for r in records]
    mean_nats, se_nats = _mean_se(vals)
    return {
        "n_queries": len(records),
        "n_bytes": int(sum(int(r["n_bytes"]) for r in records)),
        "nats_per_byte": mean_nats,
        "bpb": bpb_from_nats(mean_nats),
        "se_bpb": bpb_from_nats(se_nats) if math.isfinite(se_nats) else None,
        "fact_bpb": bpb_from_nats(mean_nats),
    }


def score_synth_fact_eval(
    adapter: ArmLogprobs,
    cards: Mapping[str, Any],
    queries: Sequence[Any],
    *,
    train_data: bytes | None = None,
    check_overlap: bool = True,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Exact-span CE over held-out synthetic facts, broken down by kind/domain.

    Every query is teacher-forced with context ``prompt + " "`` and scored
    over its gold bytes.  The held-out fact cards are checked against the
    training bytes (full card text containment) when ``check_overlap`` is on.
    """
    if check_overlap and train_data is not None:
        train_blob = bytes(train_data)
        for fid, card in cards.items():
            card_bytes = card.text.encode("utf-8")
            if card_bytes and card_bytes in train_blob:
                raise ce_ruler.OverlapError(
                    f"held-out synth card {fid!r} appears in the training bytes"
                )

    raw_adapter: ArmLogprobs | None = None
    cache_adapter: Any = None
    if isinstance(adapter, ArmLogprobs):
        raw_adapter = adapter
    elif (
        hasattr(adapter, "base")
        and isinstance(adapter.base, ArmLogprobs)
        and hasattr(adapter, "cache")
        and hasattr(adapter, "stack")
        and hasattr(adapter, "model")
    ):
        raw_adapter = adapter.base
        cache_adapter = adapter

    records: list[dict[str, Any]] = []
    if queries and raw_adapter is not None:
        nlls_out: list[float | None] = [None] * len(queries)
        miss_indices: list[int] = []
        combined_list: list[bytes] = []
        start_offsets: list[int] = []
        query_strs: list[str] = []
        meta: list[tuple[Any, str, int, bytes, bytes]] = []
        use_span_cache = _stage_cache_allowed_for_multi_doc(
            cache_adapter, raw_adapter, len(queries)
        )
        for idx, query in enumerate(queries):
            domain = getattr(query, "domain", "")
            if not domain and query.fid in cards:
                domain = cards[query.fid].domain
            context = query.prompt.encode("utf-8") + b" "
            gold = query.gold.encode("utf-8")
            if not gold:
                raise ValueError("cannot score an empty span")
            meta.append((query, domain, len(gold), context, gold))
            if use_span_cache:
                hit = cache_adapter.cache.get_span_ce(
                    cache_adapter.stack,
                    cache_adapter.model,
                    raw_adapter,
                    context,
                    gold,
                )
                if hit is not None:
                    nlls_out[idx] = float(hit)
                    continue
            miss_indices.append(idx)
            combined_list.append(context + gold)
            start_offsets.append(len(context))
            query_strs.append(query.prompt)
        if miss_indices:
            miss_nlls = raw_adapter.slice_nll_batch(
                combined_list,
                queries=query_strs,
                start_offsets=start_offsets,
                batch_size=batch_size,
            )
            for idx, nll in zip(miss_indices, miss_nlls):
                nlls_out[idx] = float(nll)
                if use_span_cache and math.isfinite(float(nll)):
                    _, _, _, context, gold = meta[idx]
                    cache_adapter.cache.store_span_ce(
                        cache_adapter.stack,
                        cache_adapter.model,
                        raw_adapter,
                        context,
                        gold,
                        float(nll),
                    )
        for (query, domain, n_bytes, _, _), nll in zip(meta, nlls_out):
            assert nll is not None
            records.append(
                {
                    "qid": query.qid,
                    "fid": query.fid,
                    "kind": query.kind,
                    "domain": domain,
                    "n_bytes": n_bytes,
                    "nats_per_byte": nll,
                    "bpb": bpb_from_nats(nll),
                }
            )
    else:
        for query in queries:
            domain = getattr(query, "domain", "")
            if not domain and query.fid in cards:
                domain = cards[query.fid].domain
            context = query.prompt.encode("utf-8") + b" "
            gold = query.gold.encode("utf-8")
            nll = adapter.score_span_ce(context, gold, query=query.prompt)
            records.append(
                {
                    "qid": query.qid,
                    "fid": query.fid,
                    "kind": query.kind,
                    "domain": domain,
                    "n_bytes": len(gold),
                    "nats_per_byte": nll,
                    "bpb": bpb_from_nats(nll),
                }
            )
    overall = _synth_group_summary(records)
    by_kind = {
        kind: _synth_group_summary([r for r in records if r["kind"] == kind])
        for kind in ("exact_span", "generation")
    }
    domains = sorted({r["domain"] for r in records if r["domain"]})
    by_domain = {
        domain: _synth_group_summary([r for r in records if r["domain"] == domain])
        for domain in domains
    }
    return {
        "status": "MEASURED",
        "n_cards": len(cards),
        "n_queries": len(records),
        "n_bytes": overall["n_bytes"],
        "nats_per_byte": overall["nats_per_byte"],
        "bpb": overall["bpb"],
        "fact_bpb": overall["fact_bpb"],
        "se_bpb": overall["se_bpb"],
        "by_kind": by_kind,
        "by_domain": by_domain,
        "overlap_guard": bool(check_overlap and train_data is not None),
        "scoring": "teacher-forced CE over gold bytes with prompt + ' ' context",
        "per_query": records,
    }


# ---------------------------------------------------------------------------
# generation recall (serving decode path)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationCase:
    case_id: str
    group: str
    prompt: bytes
    gold: bytes
    source: str = ""


def synth_generation_cases(queries: Sequence[Any]) -> list[GenerationCase]:
    """All synth_fact_eval queries as generation cases (prompt + ' ' context)."""
    cases = []
    for query in queries:
        prompt = query.prompt.encode("utf-8") + b" "
        cases.append(
            GenerationCase(
                case_id=query.qid,
                group=query.kind,
                prompt=prompt,
                gold=query.gold.encode("utf-8"),
                source="synth_fact_eval",
            )
        )
    return cases


def short_domain_prompt_cases(
    corpus,
    *,
    prompt_bytes: int = 64,
    gold_bytes: int = 16,
    tasks: Sequence[str] = ("T1", "T2", "T3"),
) -> list[GenerationCase]:
    """Short held-out continuation cases from each task's eval split.

    Prompt is the first ``prompt_bytes`` of the first eval doc; gold is the
    following ``gold_bytes`` (used as a short T1-T3 generation prompt).  These
    eval bytes are only read, never trained on or retrieved.
    """
    cases: list[GenerationCase] = []
    for task in tasks:
        split = corpus.tasks[task]
        if not split.eval_docs:
            continue
        raw = split.eval_docs[0]
        need = int(prompt_bytes) + int(gold_bytes)
        if len(raw) < need:
            continue
        prompt = raw[: int(prompt_bytes)]
        gold = raw[int(prompt_bytes) : need]
        # Prompt must not end inside a UTF-8 sequence; bytes are fine for the
        # byte model, but keep a deterministic label.
        cases.append(
            GenerationCase(
                case_id=f"{task}_eval_prompt_0",
                group=task,
                prompt=prompt,
                gold=gold,
                source=f"{task}_eval",
            )
        )
    return cases


def _select_next_token(logits, history_ids: Sequence[int], repetition_penalty: float):
    torch = pretrain.torch
    scores = logits[:, -1, :].float()
    if repetition_penalty and float(repetition_penalty) != 1.0:
        penalty = float(repetition_penalty)
        if not (penalty > 0.0):
            raise ValueError("repetition_penalty must be > 0")
        seen = set(int(i) for i in history_ids)
        if seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long, device=scores.device)
            vals = scores[0, idx]
            vals = torch.where(vals > 0, vals / penalty, vals * penalty)
            scores = scores.clone()
            scores[0, idx] = vals
    return torch.argmax(scores, dim=-1, keepdim=True)


def evaluate_generation_recall(
    model,
    cases: Sequence[GenerationCase],
    *,
    device=None,
    retrieval=None,
    retrieval_query_bytes: int = 512,
    max_new_tokens: int | None = None,
    repetition_penalty: float = 1.0,
    eval_mode: bool = True,
) -> dict[str, Any]:
    """Greedy generation recall on the serving decode path (fp32 inference).

    For each case the model prefills ``retrieval_prefix + prompt`` via
    :func:`tmt3.core.decode.serving_prefill` and generates tokens with
    :func:`tmt3.core.decode.serving_step` (greedy; optional mild repetition
    penalty).  A generated byte sequence ``g`` is compared with ``gold``:

    * ``exact_match`` - ``g.rstrip() == gold.rstrip()``
    * ``prefix_recall`` - ``gold`` is a prefix of ``g``
    * ``prefix_fraction`` - longest common prefix bytes / len(gold)
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("generation recall needs torch; set TMT_TORCH_SITE")
    from tmt3.core import decode

    was_training = getattr(model, "training", False)
    if eval_mode and hasattr(model, "eval"):
        model.eval()
    if device is None:
        device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    try:
        for case in cases:
            prefix = b""
            if retrieval is not None:
                query = case.prompt[: min(len(case.prompt), retrieval_query_bytes)]
                prefix = retrieval.prefix_for(query).prefix_bytes
            prompt = prefix + bytes(case.prompt)
            ids = torch.tensor(list(prompt) or [0], dtype=torch.long, device=device)[None]
            limit = int(
                max_new_tokens
                if max_new_tokens is not None
                else max(len(case.gold) + 4, 8)
            )
            limit = max(1, min(limit, 64))
            generated: list[int] = []
            with torch.inference_mode():
                logits, state = decode.serving_prefill(model, ids)
                next_id = _select_next_token(
                    logits, list(prompt) + generated, repetition_penalty
                )
                for step_index in range(limit):
                    token = int(next_id.item())
                    generated.append(token)
                    if token == 10:  # newline stop
                        break
                    if step_index + 1 >= limit:
                        break
                    logits, state = decode.serving_step(model, next_id, state)
                    next_id = _select_next_token(
                        logits, list(prompt) + generated, repetition_penalty
                    )
            gen_bytes = bytes(b & 0xFF for b in generated)
            stripped = gen_bytes.rstrip()
            gold = bytes(case.gold)
            lcp = 0
            for a, b in zip(stripped, gold):
                if a != b:
                    break
                lcp += 1
            exact = stripped == gold.rstrip()
            prefix_hit = stripped.startswith(gold.rstrip()) if gold.rstrip() else False
            results.append(
                {
                    "case_id": case.case_id,
                    "group": case.group,
                    "source": case.source,
                    "prompt_bytes": len(case.prompt),
                    "retrieval_prefix_bytes": len(prefix),
                    "gold": gold.decode("utf-8", errors="replace"),
                    "generated": gen_bytes.decode("utf-8", errors="replace"),
                    "exact_match": bool(exact),
                    "prefix_recall": bool(prefix_hit),
                    "prefix_fraction": float(lcp) / len(gold) if gold else 0.0,
                    "n_generated": len(generated),
                }
            )
    finally:
        if eval_mode and was_training and hasattr(model, "train"):
            model.train()

    def _agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "n_cases": 0,
                "exact_match": None,
                "prefix_recall": None,
                "prefix_fraction": None,
            }
        return {
            "n_cases": len(rows),
            "exact_match": float(np.mean([r["exact_match"] for r in rows])),
            "prefix_recall": float(np.mean([r["prefix_recall"] for r in rows])),
            "prefix_fraction": float(np.mean([r["prefix_fraction"] for r in rows])),
        }

    groups = sorted({r["group"] for r in results})
    return {
        "status": "MEASURED",
        "n_cases": len(results),
        "exact_match": _agg(results)["exact_match"],
        "prefix_recall": _agg(results)["prefix_recall"],
        "prefix_fraction": _agg(results)["prefix_fraction"],
        "by_group": {g: _agg([r for r in results if r["group"] == g]) for g in groups},
        "repetition_penalty": float(repetition_penalty),
        "max_new_tokens_policy": (
            "max_new_tokens override"
            if max_new_tokens is not None
            else "max(len(gold)+4, 8), capped at 64"
        ),
        "serving_path": "decode.serving_prefill + decode.serving_step (inference_mode)",
        "cases": results,
    }


# ---------------------------------------------------------------------------
# derived continual-learning metrics
# ---------------------------------------------------------------------------
def _get_bpb(points: Mapping[str, Any], stage: str, set_name: str) -> float | None:
    point = points.get(stage)
    if not isinstance(point, Mapping):
        return None
    entry = point.get(set_name)
    if not isinstance(entry, Mapping):
        return None
    if entry.get("status", "MEASURED") != "MEASURED":
        return None
    value = entry.get("bpb")
    if value is None:
        value = entry.get("fact_bpb")
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_synth_bpb(
    points: Mapping[str, Any], stage: str, *, group: str | None = None,
    domain: str | None = None,
) -> float | None:
    point = points.get(stage)
    if not isinstance(point, Mapping):
        return None
    entry = point.get("synth_fact_eval")
    if not isinstance(entry, Mapping) or entry.get("status", "MEASURED") != "MEASURED":
        return None
    if domain is not None:
        entry = (entry.get("by_domain") or {}).get(domain)
    elif group is not None:
        entry = (entry.get("by_kind") or {}).get(group)
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("fact_bpb")
    if value is None:
        value = entry.get("bpb")
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _task_derived(
    points: Mapping[str, Any],
    getter,
    *,
    task_order: tuple[str, ...] = ("T1", "T2", "T3"),
) -> dict[str, Any]:
    acquire: dict[str, float | None] = {}
    retain: dict[str, float | None] = {}
    final_stage = f"after_{task_order[-1]}"
    for task in task_order:
        stage_after = f"after_{task}"
        t0 = getter(points, "T0", task)
        after = getter(points, stage_after, task)
        after_final = getter(points, final_stage, task)
        acquire[task] = None if t0 is None or after is None else after - t0
        retain[task] = None if after is None or after_final is None else after_final - after
    retain_values = [v for v in retain.values() if v is not None]
    bwt = float(np.mean(retain_values)) if retain_values else None
    return {"ACQUIRE": acquire, "RETAIN": retain, "BWT": bwt}


def compute_derived_metrics(
    eval_points: Mapping[str, Any],
    *,
    task_order: tuple[str, ...] | None = None,
    n_tasks: int | None = None,
) -> dict[str, Any]:
    """ACQUIRE / RETAIN / NO_REGRESSION / BWT from per-stage eval points.

    Definitions (bpb, lower is better):

    * ``ACQUIRE_i = bpb(T_i_eval after T_i) - bpb(T_i_eval at T0)``
    * ``RETAIN_i  = bpb(T_i_eval after T_final) - bpb(T_i_eval after T_i)``
    * ``NO_REGRESSION = bpb(after T_final) - bpb(T0)`` on ``fw_retain_eval``,
      ``probes_eval`` (eval) and ``probes_eval_shift`` (eval_shift)
    * ``BWT = mean_i RETAIN_i``

    Synthetic-fact ACQUIRE/RETAIN/BWT are reported on the same stage grid
    (overall, by card domain T1/T2/T3, and by query kind).
    """
    from tmt3.cl.data import task_names

    if n_tasks is None:
        n_tasks = len(task_order) if task_order is not None else 3
    names = task_names(n_tasks)
    order = tuple(task_order) if task_order is not None else names
    if len(order) != len(names) or set(order) != set(names):
        raise ValueError("task_order must be a permutation of the configured tasks")
    final_task = order[-1]
    final_stage = f"after_{final_task}"
    stage_labels = ("T0",) + tuple(f"after_{t}" for t in order)

    def task_getter(points, stage, task):
        return _get_bpb(points, stage, f"{task}_eval")

    tasks = _task_derived(eval_points, task_getter, task_order=order)
    no_regression: dict[str, Any] = {}
    for set_name in ("fw_retain_eval", "probes_eval", "probes_eval_shift"):
        b0 = _get_bpb(eval_points, "T0", set_name)
        b_final = _get_bpb(eval_points, final_stage, set_name)
        no_regression[set_name] = {
            "bpb_T0": b0,
            f"bpb_{final_stage}": b_final,
            "delta_bpb": None if b0 is None or b_final is None else b_final - b0,
            "per_stage": {
                stage: _get_bpb(eval_points, stage, set_name)
                for stage in stage_labels
            },
        }
        if final_stage != "after_T3":
            no_regression[set_name]["bpb_after_T3"] = _get_bpb(
                eval_points, "after_T3", set_name
            )
    # Brief-facing aliases: eval / eval_shift.
    no_regression["eval"] = copy.deepcopy(no_regression["probes_eval"])
    no_regression["eval_shift"] = copy.deepcopy(no_regression["probes_eval_shift"])

    # Synth overall: ACQUIRE_i = after_T_i - T0, RETAIN_i = after_final - after_T_i.
    synth_acq: dict[str, float | None] = {}
    synth_ret: dict[str, float | None] = {}
    for task in order:
        b0 = _get_synth_bpb(eval_points, "T0")
        after = _get_synth_bpb(eval_points, f"after_{task}")
        after_final = _get_synth_bpb(eval_points, final_stage)
        synth_acq[task] = None if b0 is None or after is None else after - b0
        synth_ret[task] = None if after is None or after_final is None else after_final - after
    ret_vals = [v for v in synth_ret.values() if v is not None]
    synth_by_domain: dict[str, Any] = {}
    for domain in names:
        def domain_getter(points, stage, task, _d=domain):
            return _get_synth_bpb(points, stage, domain=_d)
        entry = _task_derived(eval_points, domain_getter, task_order=order)
        synth_by_domain[domain] = entry
    synth_by_kind: dict[str, Any] = {}
    for kind in ("exact_span", "generation"):
        def kind_getter(points, stage, task, _k=kind):
            return _get_synth_bpb(points, stage, group=_k)
        synth_by_kind[kind] = _task_derived(eval_points, kind_getter, task_order=order)

    out = {
        "definitions": {
            "ACQUIRE_i": "bpb(T_i_eval after T_i) - bpb(T_i_eval at T0)",
            "RETAIN_i": f"bpb(T_i_eval after {final_task}) - bpb(T_i_eval after T_i)",
            "NO_REGRESSION": f"bpb(after {final_task}) - bpb(T0) on retention/transfer sets",
            "BWT": "mean_i RETAIN_i",
            "units": "bits per byte (nats/byte / ln 2); lower is better",
        },
        "ACQUIRE": tasks["ACQUIRE"],
        "RETAIN": tasks["RETAIN"],
        "BWT": tasks["BWT"],
        "NO_REGRESSION": no_regression,
        "synth": {
            "ACQUIRE": synth_acq,
            "RETAIN": synth_ret,
            "BWT": float(np.mean(ret_vals)) if ret_vals else None,
            "by_domain": synth_by_domain,
            "by_kind": synth_by_kind,
        },
    }
    if order != ("T1", "T2", "T3"):
        out["task_order"] = list(order)
        out["final_stage"] = final_stage
    return out


__all__ = [
    "ArmLogprobs",
    "DEFAULT_MAX_EVAL_BYTES",
    "DEFAULT_N_SLICES",
    "DEFAULT_SLICE_BYTES",
    "GenerationCase",
    "LN2",
    "NGRAM_TRAIN_BYTES",
    "STAGE_LABELS",
    "bounded_blob",
    "bpb_from_nats",
    "compute_derived_metrics",
    "corpus_sample_bytes",
    "evaluate_ce_sets",
    "evaluate_generation_recall",
    "score_synth_fact_eval",
    "short_domain_prompt_cases",
    "synth_generation_cases",
]
