"""Independent eager FP32 reference for the two-cache TND attention contract."""

import torch


def sparse_flash_attention_tnd(
    query,
    cache1,
    cache2,
    block_table,
    req_indices,
    indices1,
    indices2,
    cu_seqlen,
    cache1_seqlens,
    softmax_scale,
    return_softmax_lse,
    attn_sink=None,
    bm=0,
):
    tokens, heads, dimension = query.shape
    batch, table_width = block_table.shape
    cu = cu_seqlen.cpu().tolist()
    if len(cu) != batch + 1 or cu[0] != 0 or cu[-1] != tokens:
        raise ValueError("cu_seqlen must contain B+1 offsets, start at 0 and end at T")
    if any(a > b for a, b in zip(cu, cu[1:])):
        raise ValueError("cu_seqlen must be nondecreasing")
    indices1 = indices1.reshape(tokens, indices1.shape[-1]).long()
    indices2 = indices2.reshape(tokens, indices2.shape[-1]).long()
    page_size = cache1.shape[1]
    flat_cache1 = cache1.reshape(-1, dimension)
    out = torch.zeros_like(query)
    lse = torch.full(
        (tokens, heads) if return_softmax_lse else (0,),
        float("-inf"),
        dtype=torch.float32,
        device=query.device,
    )
    for request, (start, end) in enumerate(zip(cu, cu[1:])):
        for token in range(start, end):
            logical = indices1[token]
            limit = table_width * page_size
            if cache1_seqlens is not None:
                limit = min(limit, int(cache1_seqlens[request]))
            logical = logical[(logical >= 0) & (logical < limit)]
            pages = block_table[request, logical // page_size].long()
            valid = (pages >= 0) & (pages < cache1.shape[0])
            slots = pages[valid] * page_size + logical[valid] % page_size
            first = flat_cache1[slots].float()
            req = int(req_indices[request])
            extra = indices2[token]
            extra = extra[(extra >= 0) & (extra < 3)]
            second = (
                cache2[req, extra].float()
                if 0 <= req < cache2.shape[0]
                else first.new_empty((0, dimension))
            )
            selected = torch.cat((first, second), dim=0)
            if selected.shape[0] == 0:
                if return_softmax_lse and attn_sink is not None:
                    lse[token] = attn_sink
                continue
            logits = query[token].float() @ selected.T * softmax_scale
            if attn_sink is not None:
                logits = torch.cat((logits, attn_sink.float()[:, None]), dim=-1)
            out[token] = (
                torch.softmax(logits, dim=-1)[:, : selected.shape[0]] @ selected
            ).to(query.dtype)
            if return_softmax_lse:
                lse[token] = torch.logsumexp(logits, dim=-1)
    return out, lse
