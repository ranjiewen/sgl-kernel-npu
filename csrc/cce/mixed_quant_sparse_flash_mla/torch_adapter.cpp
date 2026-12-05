#ifdef SGL_CPP_CCE_MIXED_QUANT_SPARSE_FLASH_MLA
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <limits>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "op_kernel/params.h"

extern "C" aclError cce_launch_mixed_mla(cce_mixed_mla::Params, aclrtStream);

namespace {
using OptionalTensor = c10::optional<at::Tensor>;
uint64_t address(const at::Tensor &tensor)
{
    return reinterpret_cast<uint64_t>(tensor.data_ptr());
}
uint64_t address(const OptionalTensor &tensor)
{
    return tensor ? address(*tensor) : 0;
}
void base_tensor(const at::Tensor &value, c10::Device device, const char *name)
{
    TORCH_CHECK(value.device() == device, name, " must be on the query NPU");
    const auto format = at_npu::native::get_npu_format(value);
    TORCH_CHECK(value.is_contiguous() && (format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW), name,
                " must have contiguous base-format storage");
    TORCH_CHECK(!value.requires_grad(), "CCE mixed MLA is forward-only");
}
void int_tensor(const at::Tensor &value, c10::Device device, int64_t elements, const char *name)
{
    base_tensor(value, device, name);
    TORCH_CHECK(value.scalar_type() == at::kInt && value.numel() == elements, name, " must be int32 with ", elements,
                " elements");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(value.data_ptr()) % 4 == 0, name, " must be 4-byte aligned");
}
cce_mixed_mla::Cache make_cache(const at::Tensor &cache, const at::Tensor &indices, const at::Tensor &table,
                                const OptionalTensor &lengths, const OptionalTensor &topk_lengths, c10::Device device,
                                int batch, int tokens, bool original)
{
    base_tensor(cache, device, "KV cache");
    TORCH_CHECK(cache.dim() == 4 && cache.size(0) > 0 && cache.size(1) > 0 && cache.size(2) == 1,
                "KV must have shape [pages,page_size,1,row_bytes]");
    TORCH_CHECK(cache.scalar_type() == at::kByte || cache.scalar_type() == at::kFloat8_e4m3fn,
                "KV storage must be uint8 or float8_e4m3fn");
    TORCH_CHECK(cache.size(3) == 528 || (!original && cache.size(3) == 288),
                "original KV requires 528B FP8 rows; compressed KV requires 528B FP8 or 288B FP4 rows");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == batch && table.size(1) > 0,
                "block table must have shape [batch,logical_pages]");
    int_tensor(table, device, table.numel(), "block table");
    TORCH_CHECK(indices.dim() == 3 && indices.size(0) == tokens && indices.size(1) == 1 && indices.size(2) > 0,
                "indices must have shape [total_query_tokens,1,topk], topk>0");
    int_tensor(indices, device, indices.numel(), "sparse indices");
    if (lengths) int_tensor(*lengths, device, batch, "KV lengths");
    if (topk_lengths) int_tensor(*topk_lengths, device, tokens, "top-k lengths");
    for (int64_t size : {cache.size(0), cache.size(1), table.size(1), indices.size(2)})
        TORCH_CHECK(size <= std::numeric_limits<int>::max() / 2, "cache dimension exceeds CCE indexing range");
    return {address(cache),     address(indices),   address(table),     address(lengths),     address(topk_lengths),
            int(cache.size(0)), int(cache.size(1)), int(table.size(1)), int(indices.size(2)), int(cache.size(3))};
}
std::tuple<at::Tensor, at::Tensor>
mixed_mla(const at::Tensor &q, const at::Tensor &original, const at::Tensor &original_indices,
          const at::Tensor &original_table, const OptionalTensor &original_lengths,
          const OptionalTensor &original_topk_lengths, const OptionalTensor &compressed,
          const OptionalTensor &compressed_indices, const OptionalTensor &compressed_table,
          const OptionalTensor &compressed_lengths, const OptionalTensor &compressed_topk_lengths,
          const OptionalTensor &cu_query, const OptionalTensor &sinks, double scale, bool return_lse)
{
    auto device = q.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU inputs");
    const c10::DeviceGuard guard(device);
    base_tensor(q, device, "query");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && (q.dim() == 3 || q.dim() == 4), "query must be BF16 TND or BSND");
    TORCH_CHECK(q.size(-1) == 512 && (q.size(-2) == 64 || q.size(-2) == 128),
                "query requires 64/128 heads and dimension 512");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 32 == 0, "query must be 32-byte aligned");
    TORCH_CHECK(original_table.dim() == 2 && original_table.size(0) > 0, "original table requires a nonempty batch");
    int64_t tokens64 = q.numel() / (q.size(-2) * 512);
    TORCH_CHECK(tokens64 > 0 && tokens64 * (q.size(-2) / 64) <= std::numeric_limits<int>::max(),
                "invalid query token count");
    int batch = original_table.size(0), tokens = tokens64, heads = q.size(-2);
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)) && static_cast<float>(scale) > 0,
                "softmax scale must be positive and finite in float32");
    if (q.dim() == 4) {
        TORCH_CHECK(q.size(0) == batch && q.size(1) > 0, "BSND query batch mismatch");
        TORCH_CHECK(!cu_query, "BSND queries use a fixed query length; use TND for cu_seqlens_q");
    } else {
        TORCH_CHECK(cu_query.has_value(), "TND queries require cu_seqlens_q");
    }
    if (cu_query) int_tensor(*cu_query, device, batch + 1, "cu_seqlens_q");
    if (sinks) {
        base_tensor(*sinks, device, "sinks");
        TORCH_CHECK(sinks->scalar_type() == at::kFloat && sinks->numel() == heads,
                    "sinks must contain one float32 value per query head");
    }
    cce_mixed_mla::Params p{};
    p.original = make_cache(original, original_indices, original_table, original_lengths, original_topk_lengths, device,
                            batch, tokens, true);
    TORCH_CHECK(compressed.has_value() == compressed_indices.has_value() &&
                    compressed.has_value() == compressed_table.has_value(),
                "compressed KV, indices and block table must be supplied together");
    if (compressed)
        p.compressed = make_cache(*compressed, *compressed_indices, *compressed_table, compressed_lengths,
                                  compressed_topk_lengths, device, batch, tokens, false);
    else
        TORCH_CHECK(!compressed_lengths && !compressed_topk_lengths, "compressed lengths require compressed KV");
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0,
                "could not query the actual Cube core count");
    auto out = at::empty_like(q);
    auto lse =
        at::empty(return_lse ? at::IntArrayRef{tokens, heads} : at::IntArrayRef{0}, q.options().dtype(at::kFloat));
    p.query = address(q);
    p.cu_query = address(cu_query);
    p.sinks = address(sinks);
    p.output = address(out);
    p.lse = return_lse ? address(lse) : 0;
    p.batch = batch;
    p.tokens = tokens;
    p.heads = heads;
    p.sequence = q.dim() == 4 ? q.size(1) : 0;
    p.cores = std::min<int64_t>(cores, tokens * (heads / 64));
    p.scale = scale;
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (auto *tensor : {&q, &original, &original_indices, &original_table})
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    for (auto *tensor : {&original_lengths, &original_topk_lengths, &compressed, &compressed_indices, &compressed_table,
                         &compressed_lengths, &compressed_topk_lengths, &cu_query, &sinks})
        if (*tensor) c10_npu::NPUCachingAllocator::recordStream((*tensor)->storage().data_ptr(), stream);
    auto status = cce_launch_mixed_mla(p, stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "mixed sparse MLA kernel launch failed: ", status);
    return {out, lse};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "mixed_quant_sparse_flash_mla(Tensor q, Tensor original, Tensor original_indices, Tensor original_table, "
        "Tensor? original_lengths, Tensor? original_topk_lengths, Tensor? compressed, Tensor? compressed_indices, "
        "Tensor? compressed_table, Tensor? compressed_lengths, Tensor? compressed_topk_lengths, "
        "Tensor? cu_query, Tensor? sinks, float scale, bool return_lse) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("mixed_quant_sparse_flash_mla", &mixed_mla);
}
#endif
