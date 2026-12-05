# sparse_flash_attention_tnd

两路共享 KV cache 的 DSV4.1 稀疏 attention；Q、K、V 的维度均为 512。

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `cce` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 接口

```python
from sgl_kernel_npu.operators.attention import sparse_flash_attention_tnd

out, lse = sparse_flash_attention_tnd(
    query, cache1, cache2, block_table, req_indices,
    cache1_topk_indices, cache2_topk_indices, cu_seqlen,
    *, cache1_seqlens=None, softmax_scale=None,
    return_softmax_lse=False, attn_sink=None, bm=None, impl="auto",
)
```

`auto` 在 arch35 上选择 `cce`，不自动回退。CCE 编译目标为 3510。

## 计算语义

对于 `cu_seqlen[b] <= t < cu_seqlen[b+1]`：

```text
i = cache1_topk_indices[t, j]
k1 = cache1[block_table[b, i // page_size], i % page_size, 0, :]
s = cache2_topk_indices[t, j]
k2 = cache2[req_indices[b], s, :]
selected = concat(所有有效 k1, 所有有效 k2)
logits = query[t] @ selected.T * softmax_scale
out[t] = softmax(logits) @ selected
lse[t] = logsumexp(logits)
```

两路候选合并后只做一次归一化。重复索引保留重复的 attention 质量。
负索引、越界 token/槽位、无效物理 block 和无效 `req_indices` 均逐项屏蔽；
`-1` 后的有效项仍参与计算。整行无有效候选时输出 0，LSE 为负无穷。
不隐式添加因果 mask；需要把因果或窗口限制编码进 top-k 索引。

## 参数与返回值

`T` 为打包 query token 数，`B` 为请求数，`H` 为 query head 数。
每个 query 的候选由所有 query heads 共享，KV head 数为 1。
所有输入必须位于同一张 NPU，使用连续的基础格式；CCE 只支持前向计算。

| 参数 | 形状 / 类型 | 含义 |
| --- | --- | --- |
| `query` | `[T,H,512]`，BF16 | TND query；CCE 支持 `1 <= H <= 128`、`T >= 0`。 |
| `cache1` | `[num_blocks,page_size,1,512]`，BF16 | 分页共享 KV；两个容量维必须大于 0，page_size 不要求是 2 的幂。 |
| `cache2` | `[max_reqs,3,512]`，BF16 | 请求槽位共享 KV；`max_reqs > 0`。 |
| `block_table` | `[B,max_blocks]`，INT32 | 当前 batch 的逻辑 block 到物理 block 映射；两个维度必须大于 0。 |
| `req_indices` | `[B]`，INT32 | 当前 batch 的请求到 cache2 请求池行的映射。 |
| `cache1_topk_indices` | `[T,K1]` 或 `[T,1,K1]`，INT32 | 请求内的逻辑 token 索引；`K1 >= 0`。 |
| `cache2_topk_indices` | `[T,K2]` 或 `[T,1,K2]`，INT32 | 请求内槽位 `0..2`；`K2 >= 0`，允许重复。 |
| `cu_seqlen` | `[B+1]`，INT32 | 从 0 开始、以 T 结束的非递减前缀和；允许空请求。调用方必须保证这些值有效，CCE 不同步到 CPU 检查。 |
| `cache1_seqlens` | `[B]`，INT32 / `None` | 可选的请求有效 KV 长度，屏蔽最后一页的无效 token；默认按 block_table 容量裁剪。 |
| `softmax_scale` | float / `None` | 默认 `1/sqrt(512)`；必须是 FP32 可表示的正有限值。 |
| `return_softmax_lse` | bool / `False` | 是否返回每个 query head 的自然对数 LSE。 |
| `impl` | str / `"auto"` | `auto`、`cce` 或 `torch_native`。 |

| 返回值 | 形状 | 类型 |
| --- | --- | --- |
| `out` | `[T,H,512]` | BF16 |
| `lse` | `[T,H]`，未请求时为 `[0]` | FP32 |

## cce

在片上 gather 两路 BF16 cache，Cube 计算 QK/PV，Vector 执行 FP32 在线
softmax 和输出累加。概率转换为 BF16 后参与 PV，输出转换为 BF16。
不需要预先拼接或复制整个 cache。输入设备的当前流用于异步提交。
BF16 首地址需 32 字节对齐，INT32 首地址需 4 字节对齐。

## torch_native

独立的 PyTorch FP32 参考实现，用于正确性对照。它会读取序列前缀和与请求
映射并产生主机同步，适合精度检查，不适合作为性能基线或图捕获路径。

## 示例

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

## Sink 与 BM

`attn_sink` 为可选 FP32 `[H]` 张量，与 query 位于同一设备。每个 head 的值作为额外 logit 参与共同 softmax，其 V 为零；返回 LSE 包含 sink。使用有限值或负无穷（禁用该 head 的 sink）。仅有有限 sink 时输出为零、LSE 等于 sink。

`bm=None` 自动选择：H≥32 使用 64，否则使用 16；也可显式传入 `bm=16`、`bm=32` 或 `bm=64`，均支持尾部 head。其他取值会被拒绝。cache2 固定为 3 个槽位，旧的 4 槽位形状不再接受。
