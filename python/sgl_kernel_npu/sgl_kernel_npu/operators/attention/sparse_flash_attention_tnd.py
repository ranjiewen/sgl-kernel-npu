"""TND sparse attention over paged and per-request shared KV caches."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_fn = None


@register_impl(
    "attention.sparse_flash_attention_tnd",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.sparse_flash_attention_tnd",
    "cce",
    supported_generations={Generation.ARCH35},
)
def _cce(*args):
    return torch.ops.cce.sparse_flash_attention_tnd(*args)


@register_impl("attention.sparse_flash_attention_tnd", "torch_native")
def _torch_native(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.sparse_flash_attention_tnd import (
            sparse_flash_attention_tnd,
        )

        _torch_native_fn = sparse_flash_attention_tnd
    return _torch_native_fn(*args)


@register_operator("attention.sparse_flash_attention_tnd")
def sparse_flash_attention_tnd(
    query,
    cache1,
    cache2,
    block_table,
    req_indices,
    cache1_topk_indices,
    cache2_topk_indices,
    cu_seqlen,
    *,
    cache1_seqlens=None,
    softmax_scale=None,
    return_softmax_lse=False,
    attn_sink=None,
    bm=None,
    impl="auto",
):
    """Return (attention [T,H,512], optional FP32 LSE [T,H]).

    cache1: [blocks,page_size,1,D], addressed by request-local token indices
    through block_table [B,max_blocks]. cache2: [max_reqs,3,D], addressed by
    req_indices [B] and per-query slot indices in [0,3). Both top-k tensors
    have shape [T,K] or [T,1,K]; invalid entries are masked independently.
    cu_seqlen is an int32 [B+1] prefix sum including 0 and T. Duplicate indices
    retain their multiplicity. Causality must be encoded in the selections.

    Q, K and V all have dimension 512, following DSV4.1. auto selects CCE on
    arch35; torch_native is an eager FP32 correctness reference.
    """
    if query.dim() != 3 or query.shape[-1] != 512:
        raise ValueError("query must have TND shape [T,H,512]")
    if bm is not None and (
        not isinstance(bm, int) or isinstance(bm, bool) or bm not in (16, 32, 64)
    ):
        raise ValueError("bm must be None, 16, 32 or 64")
    dimension = query.shape[-1]
    softmax_scale = (
        1.0 / math.sqrt(dimension) if softmax_scale is None else softmax_scale
    )
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    return get_impl_by_name("attention.sparse_flash_attention_tnd", impl)(
        query,
        cache1,
        cache2,
        block_table,
        req_indices,
        cache1_topk_indices,
        cache2_topk_indices,
        cu_seqlen,
        cache1_seqlens,
        softmax_scale,
        return_softmax_lse,
        attn_sink,
        0 if bm is None else bm,
    )
