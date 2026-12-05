#ifdef SGL_CPP_CCE_SPARSE_FLASH_ATTENTION_TND
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <tuple>
#include "op_kernel/params.h"

extern "C" aclError cce_launch_sfa_tnd_m16(cce_sfa_tnd::Params, aclrtStream);
extern "C" aclError cce_launch_sfa_tnd_m32(cce_sfa_tnd::Params, aclrtStream);
extern "C" aclError cce_launch_sfa_tnd_m64(cce_sfa_tnd::Params, aclrtStream);

namespace {
using OptionalTensor = c10::optional<at::Tensor>;
uint64_t address(const at::Tensor &tensor)
{
    return reinterpret_cast<uint64_t>(tensor.data_ptr());
}
void check_tensor(const at::Tensor &tensor, c10::Device device, at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(tensor.device() == device, name, " must be on the query NPU");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
    const auto format = at_npu::native::get_npu_format(tensor);
    TORCH_CHECK(tensor.is_contiguous() && (format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW), name,
                " must use contiguous base-format storage");
    TORCH_CHECK(!tensor.requires_grad(), "CCE TND sparse attention is forward-only");
    const auto alignment = dtype == at::kBFloat16 ? 32 : 4;
    TORCH_CHECK(address(tensor) % alignment == 0, name, " has an unaligned base address");
    for (auto size : tensor.sizes())
        TORCH_CHECK(size <= std::numeric_limits<int>::max(), name, " dimension exceeds CCE indexing range");
}
int check_indices(const at::Tensor &indices, c10::Device device, int tokens, const char *name)
{
    check_tensor(indices, device, at::kInt, name);
    TORCH_CHECK((indices.dim() == 2 || (indices.dim() == 3 && indices.size(1) == 1)) && indices.size(0) == tokens, name,
                " must have shape [T,K] or [T,1,K]");
    return indices.size(-1);
}
std::tuple<at::Tensor, at::Tensor> attention(const at::Tensor &query, const at::Tensor &cache1,
                                             const at::Tensor &cache2, const at::Tensor &block_table,
                                             const at::Tensor &req_indices, const at::Tensor &indices1,
                                             const at::Tensor &indices2, const at::Tensor &cu_seqlen,
                                             const OptionalTensor &cache1_seqlens, double scale, bool return_lse,
                                             const OptionalTensor &sink, int64_t bm)
{
    auto device = query.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    const c10::DeviceGuard guard(device);
    check_tensor(query, device, at::kBFloat16, "query");
    TORCH_CHECK(query.dim() == 3, "query must have TND shape [T,H,D]");
    const int tokens = query.size(0), heads = query.size(1), dimension = query.size(2);
    TORCH_CHECK(heads >= 1 && heads <= 128, "heads must be in [1,128]");
    TORCH_CHECK(dimension == 512, "DSV4.1 shared K/V requires head_dim=512");
    TORCH_CHECK(int64_t(tokens) * ((heads + 15) / 16) <= std::numeric_limits<int>::max(), "too many query jobs");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)) && static_cast<float>(scale) > 0,
                "softmax_scale must be finite and positive in float32");
    check_tensor(cache1, device, at::kBFloat16, "cache1");
    check_tensor(cache2, device, at::kBFloat16, "cache2");
    TORCH_CHECK(cache1.dim() == 4 && cache1.size(0) > 0 && cache1.size(1) > 0 && cache1.size(2) == 1 &&
                    cache1.size(3) == dimension,
                "cache1 must have shape [num_blocks,page_size,1,D]");
    TORCH_CHECK(cache2.dim() == 3 && cache2.size(0) > 0 && cache2.size(1) == 3 && cache2.size(2) == dimension,
                "cache2 must have shape [max_reqs,3,D]");
    check_tensor(block_table, device, at::kInt, "block_table");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) > 0 && block_table.size(1) > 0,
                "block_table must have shape [B,max_blocks]");
    const int batch = block_table.size(0);
    check_tensor(req_indices, device, at::kInt, "req_indices");
    check_tensor(cu_seqlen, device, at::kInt, "cu_seqlen");
    TORCH_CHECK(req_indices.dim() == 1 && req_indices.size(0) == batch, "req_indices must have shape [B]");
    TORCH_CHECK(cu_seqlen.dim() == 1 && cu_seqlen.numel() == int64_t(batch) + 1,
                "cu_seqlen must have shape [B+1], start at 0 and end at T");
    if (cache1_seqlens) {
        check_tensor(*cache1_seqlens, device, at::kInt, "cache1_seqlens");
        TORCH_CHECK(cache1_seqlens->dim() == 1 && cache1_seqlens->numel() == batch,
                    "cache1_seqlens must have shape [B]");
    }
    TORCH_CHECK(bm == 0 || bm == 16 || bm == 32 || bm == 64, "bm must be 0 (auto), 16, 32 or 64");
    if (sink) {
        check_tensor(*sink, device, at::kFloat, "attn_sink");
        TORCH_CHECK(sink->dim() == 1 && sink->numel() == heads, "attn_sink must have shape [H]");
    }
    const int topk1 = check_indices(indices1, device, tokens, "cache1_topk_indices");
    const int topk2 = check_indices(indices2, device, tokens, "cache2_topk_indices");
    TORCH_CHECK(int64_t(topk1) + topk2 <= std::numeric_limits<int>::max() - 31, "too many candidates");
    auto out = at::empty_like(query);
    auto lse =
        at::empty(return_lse ? at::IntArrayRef{tokens, heads} : at::IntArrayRef{0}, query.options().dtype(at::kFloat));
    if (tokens == 0) return {out, lse};
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0,
                "could not query Cube core count");
    cce_sfa_tnd::Params p{};
    p.sinks = sink ? address(*sink) : 0;
    p.query = address(query);
    p.cache1 = address(cache1);
    p.cache2 = address(cache2);
    p.block_table = address(block_table);
    p.req_indices = address(req_indices);
    p.indices1 = address(indices1);
    p.indices2 = address(indices2);
    p.cu_seqlen = address(cu_seqlen);
    p.cache1_seqlens = cache1_seqlens ? address(*cache1_seqlens) : 0;
    p.output = address(out);
    p.lse = return_lse ? address(lse) : 0;
    p.tokens = tokens;
    p.heads = heads;
    p.batch = batch;
    const int tile = bm ? bm : (heads >= 32 ? 64 : 16);
    p.cores = std::min<int64_t>(cores, int64_t(tokens) * ((heads + tile - 1) / tile));
    p.blocks = cache1.size(0);
    p.page_size = cache1.size(1);
    p.page_shift = (p.page_size & (p.page_size - 1)) == 0 ? __builtin_ctz(static_cast<unsigned>(p.page_size)) : -1;
    p.table_width = block_table.size(1);
    p.max_reqs = cache2.size(0);
    p.topk1 = topk1;
    p.topk2 = topk2;
    p.scale = scale;
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    TORCH_CHECK(stream.stream() != nullptr, "could not acquire current NPU stream");
    for (auto *tensor : {&query, &cache1, &cache2, &block_table, &req_indices, &indices1, &indices2, &cu_seqlen})
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    if (cache1_seqlens) c10_npu::NPUCachingAllocator::recordStream(cache1_seqlens->storage().data_ptr(), stream);
    if (sink) c10_npu::NPUCachingAllocator::recordStream(sink->storage().data_ptr(), stream);
    auto status = tile == 64   ? cce_launch_sfa_tnd_m64(p, stream.stream())
                  : tile == 32 ? cce_launch_sfa_tnd_m32(p, stream.stream())
                               : cce_launch_sfa_tnd_m16(p, stream.stream());
    TORCH_CHECK(status == ACL_SUCCESS, "CCE TND sparse attention launch failed");
    return {out, lse};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "sparse_flash_attention_tnd(Tensor query, Tensor cache1, Tensor cache2, Tensor block_table, "
        "Tensor req_indices, Tensor cache1_topk_indices, Tensor cache2_topk_indices, Tensor cu_seqlen, "
        "Tensor? cache1_seqlens, float softmax_scale, bool return_softmax_lse, Tensor? attn_sink, int bm) -> (Tensor, "
        "Tensor)");
}
TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("sparse_flash_attention_tnd", &attention);
}
#endif
