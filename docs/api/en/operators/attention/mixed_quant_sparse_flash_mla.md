# Mixed-quant shared-KV attention

## Hardware support

| Implementation | ARCH22 / A3 | ARCH35 / A5 |
| --- | --- | --- |
| `cann_ops_transformers_cann920` | Unsupported | Supported |
| `ops_transformers_cann910` | Unsupported | Supported |
| `ascendc` | Unsupported | Supported |
| `cce` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import mixed_quant_sparse_flash_mla

def mixed_quant_sparse_flash_mla(q, *, quant_mode=1, rope_head_dim=64, cmp_ratio=1, softmax_scale=1.0, impl='auto', **kwargs):
    ...
```

`auto` selects the initialized SDK production path: original bindings on CANN 9.1, released bindings on CANN 9.2. Execution failures never trigger another backend.

## Description

A5 only. The migrated layout has 448 NoPE and 64 RoPE features. Reader and writer must use the same SDK-selected packing.

Dequantize each 64-value NoPE group as `K = payload × scale`, concatenate the unquantized RoPE tail, then apply sparse attention. CANN 9.1 rows are 640 bytes with E8M0 scales; released rows are 608 bytes with BF16 scales.

## Parameters

| Name | Type | Default | Contract |
| --- | --- | --- | --- |
| q | Tensor | required | [T,H,D] TND or [B,S,H,D] BSND; NPU in production |
| quant_mode | int / str | 1 | Indexer 1=FP8, 2=INT8; packed KV None selects SDK format |
| rope_head_dim | int | 64 | 64 RoPE features in the migrated mixed-quant layout |
| cmp_ratio | int | 1 | Compression ratio for compressed-KV visibility |
| softmax_scale | float | 1.0 | Multiplier on QK logits before softmax |
| impl | str | 'auto' | Registered implementation; auto selects the SDK path; never falls back to torch_native |

### Keyword arguments

| Name | Type | Contract |
| --- | --- | --- |
| ori_kv / cmp_kv | Tensor / None | Original/optional compressed paged KV [pages,page_size,1,D]; BF16 or SDK-selected packed bytes. |
| ori_block_table / cmp_block_table | int32 Tensor / None | [B,max_pages] logical-to-physical page tables. |
| cu_seqlens_q / seqused_q | int32 Tensor / None | [B+1] cumulative query offsets / [B] query lengths. |
| seqused_ori_kv / seqused_cmp_kv / cmp_residual_kv | int32 Tensor / None | [B] original/compressed/residual KV lengths; configure consistently with cmp_ratio. |
| ori_sparse_indices / cmp_sparse_indices | int32 Tensor / None | Logical Top-K positions; -1 padding. |
| ori_topk_length / cmp_topk_length | int32 Tensor / None | Per-row valid Top-K lengths; CANN 9.1 support is restricted. |
| sinks | Tensor / None | Optional per-head softmax sink logits. |
| metadata | Tensor / DSV4SparseMLAMetadata / None | Build with matching metadata implementation; native bytes are not reference descriptors. |
| softmax_scale / cmp_ratio | float / int | Attention scale / compression ratio; reference defaults 1.0 / 1. |
| ori_mask_mode / cmp_mask_mode | int | Reference supports original explicit 0 or SWA 4; compressed 0 or causal 3. |
| ori_win_left / ori_win_right | int | Original visibility window; reference defaults 127 / 0. |
| layout_q / layout_kv | str | Reference defaults TND / PA_BBND; BSND queries also supported. |
| return_softmax_lse | bool | Default False; unused LSE is an empty FP32 tensor. |
| quant_mode / rope_head_dim | int / int | Mixed-quant mode 1 and 64 RoPE features in the migrated layout. |

## Return value

| Name | Type | Contract |
| --- | --- | --- |
| out | Tensor | Query token/head geometry with KV value width, query activation dtype. |
| lse | FP32 Tensor | Per-query/head LSE if requested, otherwise empty. |

## cann_ops_transformers_cann920

Uses the CANN 9.2 binding and rejects a different initialized SDK. `auto` dispatches by the cached SDK version. A5 KV reader/writer formats are derived from the same version before allocation; each operator requires only its own binding.

## ops_transformers_cann910

Source: [ops-transformer experimental](https://gitcode.com/cann/ops-transformer/tree/6f0d3ec620b338cab4f2d00322ff2e0d141419d2/experimental/attention/kv_quant_sparse_attn_sharedkv). The kernel source is experimental ops-transformer. Its custom_ops Python/C++ bridge may be distributed from cann-recipes-infer; the implementation name records kernel provenance, not the bridge package name. Requires window-only original-KV inputs. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## ascendc

Source: [sgl-kernel-npu DSpark device kernel](https://github.com/sgl-project/sgl-kernel-npu/blob/26ec66efe01f8acef43db55da679107702876b23/csrc/kv_quant_sparse_attn_sharedkv/op_kernel/kv_quant_sparse_attn_sharedkv.cpp). The C++ wrapper directly launches the checked-in Ascend C kernel; this is not inferred from the Torch namespace. Requires explicit sparse original-KV inputs. The CANN 9.1 ABI conversion stays in this operator module; an initialized CANN 9.2 SDK is rejected.

## torch_native

Independent eager PyTorch reference for correctness; never an automatic production or graph-capture fallback. Metadata descriptors are not native tiling bytes. Modes outside the documented reference domain are rejected.

## cce

Select `impl="cce"` explicitly on ARCH35. `auto` retains its SDK-selected backend. This backend accepts FlashMLA V4.1 byte layouts, independently of the SDK-selected 608B/640B layouts above:

| Cache | Bytes per row | Encoding |
| --- | --- | --- |
| Original | 528 | 512 E4M3 values followed by 16 E8M0 scales, one per 32 values |
| Compressed | 528 or 288 | The same FP8 encoding, or 256 packed E2M1 bytes followed by 32 E4M3 scales, one per 16 values; even elements occupy the low nibble |

Queries are contiguous BF16 `[T,H,512]` or `[B,S,H,512]`, with `H=64` or `128`. Both caches use contiguous `uint8` or `float8_e4m3fn` storage `[pages,page_size,1,row_bytes]`, `layout_kv="PA_BBND"`, and separate int32 page tables. Sparse indices are logical positions with shape `[T,1,K]`, including when queries use BSND. Each supplied cache needs its own indices and page table; original KV is required and compressed KV is optional. `K` may have a partial final tile. Negative/out-of-range positions and entries beyond the optional per-token top-k lengths are ignored. Optional `[B]` KV lengths limit visibility; without them the page table defines capacity.

Use `ori_mask_mode=cmp_mask_mode=0`, `cmp_ratio=1`, `quant_mode=1`, and `rope_head_dim=64`. TND requires valid nondecreasing int32 `cu_seqlens_q` boundaries `[B+1]` covering all query tokens. BSND uses its fixed sequence dimension and does not accept cumulative boundaries. The backend does not accept opaque metadata, window/causal modes, residual caches or other scheduling hints. All device inputs must be on the query device in contiguous base-format storage; this is a forward-only backend.

Both selected caches participate in one softmax. BF16 QK/PV use FP32 accumulation. Optional float32 per-head sinks participate in normalization and LSE. An empty row returns zeros and LSE `-inf`, or the sink logit when a sink is present. Output matches the query shape; requested LSE has shape `[T,H]`. The backend queries the actual Cube core count for scheduling.

```python
out, lse = mixed_quant_sparse_flash_mla(
    q, ori_kv=fp8_cache, cmp_kv=fp4_cache,
    ori_block_table=original_pages, cmp_block_table=compressed_pages,
    ori_sparse_indices=original_indices, cmp_sparse_indices=compressed_indices,
    seqused_ori_kv=original_lengths, seqused_cmp_kv=compressed_lengths,
    layout_q="BSND", layout_kv="PA_BBND", ori_mask_mode=0, cmp_mask_mode=0,
    softmax_scale=512**-0.5, return_softmax_lse=True, impl="cce",
)
```

Build with `--arch-version 3510 --ops cce_mixed_quant_sparse_flash_mla`. The independent reference also decodes these two V4.1 layouts. Public-interface tests are in `tests/python/operators/attention/test_mixed_quant_sparse_flash_mla_cce.py`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import mixed_quant_sparse_flash_mla

q = torch.randn(1, 1, 512, device="npu", dtype=torch.bfloat16)
i32 = lambda values: torch.tensor(values, device="npu", dtype=torch.int32)
kw = dict(cu_seqlens_q=i32([0, 1]), seqused_ori_kv=i32([1]),
          ori_block_table=i32([[0]]), layout_q="TND", layout_kv="PA_BBND",
          ori_mask_mode=4, cmp_mask_mode=3, cmp_ratio=1)
from sgl_kernel_npu.operators.mem_cache import get_npu_kv_quant_path, kv_compress_epilog
path = get_npu_kv_quant_path()  # A5 only.
cache = torch.empty(1, 128, 1, path.packed_dim(448, 64), device="npu", dtype=torch.uint8)
kv_compress_epilog(cache, q[:, 0], i32([0]), impl="auto")
kw.update(quant_mode=1, rope_head_dim=64)
out, lse = mixed_quant_sparse_flash_mla(q, ori_kv=cache, impl="torch_native", **kw)
```

Build/install the current wheel and initialize the SDK first. The example demonstrates the API; it does not establish NPU accuracy, performance or model inference.

```bash
python3 -m pytest tests/python/operators/attention/test_mixed_quant_sparse_flash_mla.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```

[Upstream operators](https://github.com/Ascend/ops-transformer)
