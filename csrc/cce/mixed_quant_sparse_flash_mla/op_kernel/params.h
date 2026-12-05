#pragma once
#include <cstdint>

namespace cce_mixed_mla {
struct Cache {
    uint64_t data, indices, table, lengths, topk_lengths;
    int pages, page_size, table_width, topk, row_bytes;
};
struct Params {
    uint64_t query, cu_query, sinks, output, lse;
    Cache original, compressed;
    int batch, tokens, heads, sequence, cores;
    float scale;
};
static_assert(sizeof(Cache) == 64, "host/device cache argument ABI");
static_assert(sizeof(Params) == 192, "host/device launch argument ABI");
}  // namespace cce_mixed_mla
