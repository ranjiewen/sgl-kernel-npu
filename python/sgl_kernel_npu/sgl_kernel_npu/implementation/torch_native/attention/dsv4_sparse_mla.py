"""DSV4 shared-KV sparse MLA reference for paged and packed KV caches."""

import torch

from .dsv4_sparse_mla_metadata import DSV4SparseMLAMetadata


def _fp8_to_float(value):
    if str(value.dtype).startswith("torch.float8_") and value.device.type != "cpu":
        return value.view(torch.uint8).cpu().view(value.dtype).float().to(value.device)
    return value.float()


def _unpack_dsv4_packed_kv(cache):
    rows = cache.view(torch.uint8).reshape(-1, cache.shape[-1])
    if rows.shape[-1] == 528:
        values = _fp8_to_float(rows[:, :512].contiguous().view(torch.float8_e4m3fn))
        codes = rows[:, 512:].to(torch.int32)
        scales = torch.pow(2.0, (codes - 127).float())
        scales = torch.where(codes == 255, torch.nan, scales)
        return (
            (values.reshape(-1, 16, 32) * scales.unsqueeze(-1))
            .flatten(1)
            .bfloat16()
            .float()
        )
    if rows.shape[-1] == 288:
        payload = rows[:, :256]
        codes = torch.stack((payload & 15, payload >> 4), -1).flatten(1)
        magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=cache.device)
        values = magnitudes[(codes & 7).long()]
        values = torch.where((codes & 8) != 0, -values, values)
        scales = _fp8_to_float(rows[:, 256:].contiguous().view(torch.float8_e4m3fn))
        return (
            (values.reshape(-1, 32, 16) * scales.unsqueeze(-1))
            .flatten(1)
            .bfloat16()
            .float()
        )
    if rows.shape[-1] not in (608, 640):
        raise NotImplementedError(
            "reference supports 288B/528B V4.1 and 608B/640B V4 KV rows"
        )
    rope = rows[:, :128].contiguous().view(torch.bfloat16).float()
    nope = _fp8_to_float(
        rows[:, 128:576].contiguous().view(torch.float8_e4m3fn)
    ).reshape(-1, 7, 64)
    if rows.shape[-1] == 640:
        exponent = rows[:, 576:583].to(torch.int32) - 127
        scales = torch.pow(2.0, exponent.float()).reshape(-1, 7, 1)
    else:
        scales = (
            rows[:, 576:590].contiguous().view(torch.bfloat16).float().reshape(-1, 7, 1)
        )
    return torch.cat(((nope * scales).flatten(1), rope), -1)


def _paged_rows(cache, table, batch, positions, quantized, decoded=None):
    slots = (
        table[batch, positions // cache.shape[1]].long() * cache.shape[1]
        + positions % cache.shape[1]
    )
    rows = (
        decoded
        if decoded is not None
        else (
            _unpack_dsv4_packed_kv(cache)
            if quantized
            else cache.reshape(-1, cache.shape[-1]).float()
        )
    )
    return rows[slots]


def dsv4_sparse_mla(
    q,
    *,
    ori_kv,
    ori_block_table,
    seqused_ori_kv=None,
    cu_seqlens_q=None,
    seqused_q=None,
    cmp_kv=None,
    cmp_block_table=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_sparse_indices=None,
    ori_topk_length=None,
    cmp_sparse_indices=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    softmax_scale=1.0,
    cmp_ratio=1,
    ori_mask_mode=4,
    cmp_mask_mode=0,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
    quant_mode=None,
    rope_head_dim=64,
):
    if layout_q not in ("TND", "BSND") or layout_kv != "PA_BBND":
        raise NotImplementedError("reference supports TND/BSND queries with PA_BBND KV")
    if ori_kv.shape[-2] != 1 or (cmp_kv is not None and cmp_kv.shape[-2] != 1):
        raise NotImplementedError("reference supports one shared KV head")
    if ori_mask_mode not in (0, 4) or cmp_mask_mode not in (0, 3):
        raise NotImplementedError(
            "reference supports explicit/SWA original KV and causal compressed KV"
        )
    if metadata is not None and not isinstance(metadata, DSV4SparseMLAMetadata):
        raise TypeError("torch_native requires torch_native metadata")
    quantized = quant_mode is not None
    v41 = quantized and ori_kv.shape[-1] == 528
    if quantized and (quant_mode != 1 or rope_head_dim != 64):
        raise NotImplementedError("reference supports quant_mode=1, rope_head_dim=64")
    query = q.reshape(-1, q.shape[-2], q.shape[-1])
    batch = ori_block_table.shape[0]
    if cu_seqlens_q is not None:
        boundaries = cu_seqlens_q.tolist()
    elif layout_q == "BSND":
        boundaries = list(range(0, (batch + 1) * q.shape[1], q.shape[1]))
    else:
        boundaries = None
    if boundaries is None:
        if seqused_q is None:
            raise ValueError("TND queries need cu_seqlens_q or seqused_q")
        boundaries = [0] + seqused_q.cumsum(0).tolist()
    out = torch.zeros_like(query)
    lse = torch.full(query.shape[:-1], -torch.inf, dtype=torch.float32, device=q.device)
    original_rows = _unpack_dsv4_packed_kv(ori_kv) if quantized else None
    compressed_rows = (
        _unpack_dsv4_packed_kv(cmp_kv) if quantized and cmp_kv is not None else None
    )
    original_topk_lengths = (
        ori_topk_length.reshape(-1) if ori_topk_length is not None else None
    )
    compressed_topk_lengths = (
        cmp_topk_length.reshape(-1) if cmp_topk_length is not None else None
    )
    for b in range(batch):
        length = (
            int(seqused_ori_kv[b])
            if seqused_ori_kv is not None
            else ori_block_table.shape[1] * ori_kv.shape[1]
        )
        qlen = boundaries[b + 1] - boundaries[b]
        for t in range(boundaries[b], boundaries[b + 1]):
            pos = length - qlen + t - boundaries[b]
            if ori_sparse_indices is not None:
                positions = ori_sparse_indices[t, 0].long()
                if original_topk_lengths is not None:
                    positions = positions[: int(original_topk_lengths[t])]
                positions = positions[(positions >= 0) & (positions < length)]
            else:
                positions = torch.arange(
                    max(0, pos - ori_win_left),
                    min(length, pos + ori_win_right + 1),
                    device=q.device,
                )
            rows = [
                _paged_rows(
                    ori_kv, ori_block_table, b, positions, quantized, original_rows
                )
            ]
            if cmp_kv is not None:
                visible = (
                    int(seqused_cmp_kv[b])
                    if seqused_cmp_kv is not None
                    else cmp_block_table.shape[1] * cmp_kv.shape[1]
                )
                if not (v41 and cmp_mask_mode == 0):
                    visible = min(visible, (pos + 1) // cmp_ratio)
                if cmp_sparse_indices is None:
                    selected = torch.arange(visible, device=q.device)
                else:
                    selected = cmp_sparse_indices[t, 0].long()
                    if compressed_topk_lengths is not None:
                        selected = selected[: int(compressed_topk_lengths[t])]
                    selected = selected[(selected >= 0) & (selected < visible)]
                rows.append(
                    _paged_rows(
                        cmp_kv, cmp_block_table, b, selected, quantized, compressed_rows
                    )
                )
            kv = torch.cat(rows, 0)
            if kv.shape[0] == 0:
                if sinks is not None:
                    lse[t] = sinks.float().reshape(-1)
                continue
            scores = query[t].float() @ kv.T * softmax_scale
            if sinks is not None:
                sink = sinks.float().reshape(-1, 1).expand(query.shape[1], 1)
                scores = torch.cat((scores, sink), -1)
            weights = scores.softmax(-1)[..., : kv.shape[0]]
            out[t] = (weights @ kv).to(q.dtype)
            lse[t] = scores.logsumexp(-1)
    return out.reshape_as(q), (
        lse
        if return_softmax_lse
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )
