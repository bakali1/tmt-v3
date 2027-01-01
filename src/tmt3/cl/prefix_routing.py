"""Static byte-prefix operations for prototype routing."""

SUPPORTED_ROUTE_PREFIX_LENS = (64, 1024)


def resolve_route_prefix_len(route_prefix_len: int | None, seq_len: int) -> int:
    if route_prefix_len is None:
        return int(seq_len)
    length = int(route_prefix_len)
    if length not in SUPPORTED_ROUTE_PREFIX_LENS:
        raise ValueError(f"route_prefix_len must be one of {SUPPORTED_ROUTE_PREFIX_LENS}")
    return length


def slice_prefix_ids(ids, prefix_len: int | None):
    """Accept batched tensor IDs or their NumPy byte windows."""
    return ids if prefix_len is None else ids[:, :min(prefix_len, ids.shape[1])]


def slice_prefix_bytes(data: bytes, prefix_len: int | None) -> bytes:
    return data[:prefix_len]


def pool_prefix_hidden_fp32(hidden, prefix_len: int | None = None):
    if prefix_len is not None:
        hidden = hidden[:, :min(prefix_len, hidden.size(1)), :].float()
    return hidden.mean(dim=1).float()
