# sparse_flash_attention_tnd

DSV4.1 sparse attention over two shared KV caches. Q, K and V all have width 512.

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `cce` | Unsupported | Supported |
| `torch_native` | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import sparse_flash_attention_tnd

out, lse = sparse_flash_attention_tnd(
    query, cache1, cache2, block_table, req_indices,
    cache1_topk_indices, cache2_topk_indices, cu_seqlen,
    *, cache1_seqlens=None, softmax_scale=None,
    return_softmax_lse=False, attn_sink=None, bm=None, impl="auto",
)
```

`auto` selects `cce` on arch35 without fallback. The CCE compilation target is 3510.

## Behavior

For `cu_seqlen[b] <= t < cu_seqlen[b+1]`:

```text
i = cache1_topk_indices[t, j]
k1 = cache1[block_table[b, i // page_size], i % page_size, 0, :]
s = cache2_topk_indices[t, j]
k2 = cache2[req_indices[b], s, :]
selected = concat(all valid k1, all valid k2)
logits = query[t] @ selected.T * softmax_scale
out[t] = softmax(logits) @ selected
lse[t] = logsumexp(logits)
```

Both sources share one softmax normalization. Duplicate indices retain their
multiplicity. Negative indices, out-of-range tokens/slots, invalid physical
blocks and invalid request pool rows are masked independently. Valid entries
after `-1` still participate. Rows with no valid candidates produce zero output
and negative-infinity LSE. Encode causal or window restrictions in the indices;
the operator does not add an implicit causal mask.

## Parameters and returns

`T` is the packed query token count, `B` the request count, and `H` the query head
count. Candidates are shared by all query heads, with one KV head. All tensors
must be contiguous base-format tensors on the same NPU. CCE is forward-only.

| Parameter | Shape / type | Meaning |
| --- | --- | --- |
| `query` | `[T,H,512]`, BF16 | TND queries; CCE supports `1 <= H <= 128` and `T >= 0`. |
| `cache1` | `[num_blocks,page_size,1,512]`, BF16 | Paged shared KV; both capacity dimensions must be positive. Page size need not be a power of two. |
| `cache2` | `[max_reqs,3,512]`, BF16 | Per-request shared KV slots; `max_reqs > 0`. |
| `block_table` | `[B,max_blocks]`, INT32 | Batch request logical-to-physical page map; both dimensions must be positive. |
| `req_indices` | `[B]`, INT32 | Batch request to cache2 request pool row map. |
| `cache1_topk_indices` | `[T,K1]` or `[T,1,K1]`, INT32 | Request-local logical token positions; `K1 >= 0`. |
| `cache2_topk_indices` | `[T,K2]` or `[T,1,K2]`, INT32 | Request-local slots `0..2`; `K2 >= 0`, duplicates allowed. |
| `cu_seqlen` | `[B+1]`, INT32 | Nondecreasing offsets starting at 0 and ending at T. Empty requests are allowed. Callers must supply valid values; CCE does not synchronize them to the CPU for validation. |
| `cache1_seqlens` | `[B]`, INT32 / `None` | Optional valid KV lengths, masking padding in the last page. Defaults to block-table capacity. |
| `softmax_scale` | float / `None` | Defaults to `1/sqrt(512)`; must remain finite and positive in FP32. |
| `return_softmax_lse` | bool / `False` | Return the natural-log LSE per query head. |
| `impl` | str / `"auto"` | `auto`, `cce`, or `torch_native`. |

| Return | Shape | Type |
| --- | --- | --- |
| `out` | `[T,H,512]` | BF16 |
| `lse` | `[T,H]`, or `[0]` when disabled | FP32 |

## cce

Gathers both BF16 caches into on-chip storage. Cube computes QK/PV, and Vector
maintains FP32 online softmax and output accumulators. Probabilities are rounded
to BF16 before PV; output is BF16. No full-cache concatenation or copy is needed.
Launches asynchronously on the input device's current stream. BF16 base addresses
require 32-byte alignment; INT32 base addresses require 4-byte alignment.

## torch_native

An independent eager PyTorch FP32 correctness reference. Reading sequence offsets
and request mappings synchronizes with the host. Use it for accuracy comparisons;
it is not a performance baseline or graph capture path.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import sparse_flash_attention_tnd

q = torch.randn(3, 64, 512, dtype=torch.bfloat16, device="npu")
c1 = torch.randn(6, 16, 1, 512, dtype=q.dtype, device=q.device)
c2 = torch.randn(8, 3, 512, dtype=q.dtype, device=q.device)
table = torch.tensor([[2, 0], [4, 1]], dtype=torch.int32, device=q.device)
req = torch.tensor([3, 1], dtype=torch.int32, device=q.device)
cu = torch.tensor([0, 2, 3], dtype=torch.int32, device=q.device)
i1 = torch.tensor([[0, 17], [2, -1], [5, 16]], dtype=torch.int32, device=q.device)
i2 = torch.tensor([[0, 2], [1, -1], [2, 0]], dtype=torch.int32, device=q.device)
out, lse = sparse_flash_attention_tnd(
    q, c1, c2, table, req, i1, i2, cu,
    return_softmax_lse=True, impl="cce",
)
```

## Sink and BM

`attn_sink` is an optional FP32 `[H]` tensor on the query device. Its per-head logit participates in the joint softmax with a zero value vector. Returned LSE includes the sink. Use finite values or negative infinity to disable a head’s sink. With only a finite sink, output is zero and LSE equals the sink.

`bm=None` selects 64 for H≥32 and 16 otherwise. Explicit `bm=16`, `bm=32`, and `bm=64` all support tail heads; other values are rejected. Cache2 now has exactly 3 slots; the previous 4-slot shape is rejected.
