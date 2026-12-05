#pragma once
#include <cstdint>

namespace cce_sfa_tnd {
struct Params {
    uint64_t sinks;
    uint64_t query, cache1, cache2, block_table, req_indices;
    uint64_t indices1, indices2, cu_seqlen, cache1_seqlens, output, lse;
    int tokens, heads, batch, cores;
    int blocks, page_size, table_width, max_reqs, topk1, topk2, page_shift;
    float scale;
};
}  // namespace cce_sfa_tnd
