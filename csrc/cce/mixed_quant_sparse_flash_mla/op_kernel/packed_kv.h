// Packed KV formats follow FlashMLA's V4.1 layouts (MIT): FP8 E4M3 with
// per-32 UE8M0 scales, and FP4 E2M1 with per-16 E4M3 scales. This file uses
// native CCE intrinsics only; there is no Ascend C device dependency.
#pragma once

#if defined(__DAV_VEC__)
namespace cce_mixed_mla {

constexpr int kGatherRows = 32;
constexpr int kRawStride = 544;
constexpr int kNzRows = kGatherRows + 1;  // One padding row avoids UB bank conflicts.
constexpr int kNzElements = kNzRows * 512;

__simd_callee__ inline vector_bf16 fp8_unpacked_to_bf16(vector_f8e4m3 value, vector_bool mask)
{
    vector_f32 even, odd;
    vcvt(even, value, mask, __cce_simd::PART_P0);
    vcvt(odd, value, mask, __cce_simd::PART_P2);
    vector_u32 low;
    vshrs(low, reinterpret_cast<vector_u32 &>(even), int16_t{16}, mask);
    vector_bf16 result;
    auto &bits = reinterpret_cast<vector_u32 &>(result);
    auto &high = reinterpret_cast<vector_u32 &>(odd);
    vor(bits, low, high, mask);  // codespell:ignore vor
    return result;
}

__simd_vf__ inline void unpack_fp8_nz(__ubuf__ uint8_t *raw, __ubuf__ bfloat16_t *scales, __ubuf__ bfloat16_t *nz,
                                      __ubuf__ uint16_t *valid = nullptr)
{
    auto mask = pset_b8(__cce_simd::PAT_ALL);
    vector_u16 index, row, zeros, special;
    vci(reinterpret_cast<vector_s16 &>(index), int16_t{0}, __cce_simd::INC_ORDER);
    vshrs(row, index, int16_t{4}, mask);
    vmuls(row, row, uint16_t(kRawStride - 16), mask);
    vadd(index, row, index, mask);
    for (int r = 0; r < kGatherRows; r += 8) {
        vector_u16 codes, bits;
        vgather2(codes, raw + r * kRawStride + 512, index, mask);
        vector_bool is_zero, is_nan;
        vcmps_eq(is_zero, codes, uint16_t{0}, mask);
        vcmps_eq(is_nan, codes, uint16_t{255}, mask);
        vshls(bits, codes, int16_t{7}, mask);
        // UE8M0 code zero is 2^-127, a BF16 subnormal; 255 is NaN.
        vbr(zeros, uint16_t{0x0040});
        vbr(special, uint16_t{0x7fc0});
        vsel(bits, zeros, bits, is_zero);
        vsel(bits, special, bits, is_nan);
        vsts(bits, reinterpret_cast<__ubuf__ uint16_t *>(scales) + r * 16, 0, __cce_simd::NORM_B16, mask);
    }
    mem_bar(__cce_simd::VST_VLD);
    auto payload = reinterpret_cast<__ubuf__ float8_e4m3_t *>(raw);
    auto sf = scales;
    auto dst = nz;
    constexpr uint32_t store = (uint32_t(kNzRows) << 16) | uint32_t(kNzRows * 8);
    for (int r = 0; r < kGatherRows; ++r) {
        vector_bf16 s0, s1, s2, s3;
        vector_u16 flag, zero;
        vector_bool keep = mask;
        vbr(zero, uint16_t{0});
        if (valid) {
            vlds(flag, valid + r, 0, __cce_simd::BRC_B16);
            vcmps_eq(keep, flag, uint16_t{1}, mask);
        }
        vlds(s0, sf, 8, __cce_simd::E2B_B16, __cce_simd::POST_UPDATE);
        vlds(s2, sf, 8, __cce_simd::E2B_B16, __cce_simd::POST_UPDATE);
        vintlv(s0, s1, s0, s0);
        vintlv(s2, s3, s2, s2);
        for (int c = 0; c < 4; ++c) {
            vector_f8e4m3 packed;
            vlds(packed, payload, 128 + (c == 3 ? kRawStride - 512 : 0), __cce_simd::UNPK_B8, __cce_simd::POST_UPDATE);
            auto values = fp8_unpacked_to_bf16(packed, mask);
            vector_bf16 scale = c == 0 ? s0 : c == 1 ? s1 : c == 2 ? s2 : s3;
            vmul(values, values, scale, mask);
            vsel(values, values, reinterpret_cast<vector_bf16 &>(zero), keep);
            vsstb(values, dst, store, mask, __cce_simd::POST_UPDATE);
        }
        dst -= 4 * kNzRows * 128 - 16;
    }
}

__simd_vf__ inline void unpack_fp4_nz(__ubuf__ uint8_t *raw, __ubuf__ bfloat16_t *scales, __ubuf__ bfloat16_t *nz,
                                      __ubuf__ uint16_t *valid = nullptr)
{
    auto mask = pset_b8(__cce_simd::PAT_ALL);
    auto raw_scales = reinterpret_cast<__ubuf__ float8_e4m3_t *>(raw + 256);
    constexpr uint32_t scale_load = (uint32_t(kRawStride / 32) << 16) | uint32_t(8 * kRawStride / 32);
    for (int r = 0; r < kGatherRows; r += 8) {
        vector_f8e4m3 packed;
        vsldb(packed, raw_scales, scale_load, mask, __cce_simd::POST_UPDATE);
        vector_f32 p0, p1, p2, p3;
        vcvt(p0, packed, mask, __cce_simd::PART_P0);
        vcvt(p1, packed, mask, __cce_simd::PART_P1);
        vcvt(p2, packed, mask, __cce_simd::PART_P2);
        vcvt(p3, packed, mask, __cce_simd::PART_P3);
        vector_u32 b0, b2;
        vshrs(b0, reinterpret_cast<vector_u32 &>(p0), int16_t{16}, mask);
        vor(b0, b0, reinterpret_cast<vector_u32 &>(p1), mask);  // codespell:ignore vor
        vshrs(b2, reinterpret_cast<vector_u32 &>(p2), int16_t{16}, mask);
        vor(b2, b2, reinterpret_cast<vector_u32 &>(p3), mask);  // codespell:ignore vor
        vector_u32 interleaved0, interleaved1;
        vintlv(interleaved0, interleaved1, b0, b2);
        auto dst_scales = reinterpret_cast<__ubuf__ uint32_t *>(scales + r * 32);
        vsts(interleaved0, dst_scales, 0, __cce_simd::NORM_B32, mask);
        vsts(interleaved1, dst_scales + 64, 0, __cce_simd::NORM_B32, mask);
    }
    mem_bar(__cce_simd::VST_VLD);
    auto payload = reinterpret_cast<__ubuf__ float4_e2m1x2_t *>(raw);
    auto sf = scales;
    auto dst = nz;
    constexpr uint32_t store = (uint32_t(kNzRows) << 16) | uint32_t(kNzRows * 8);
    for (int r = 0; r < kGatherRows; ++r) {
        vector_u16 flag, zero;
        vector_bool keep = mask;
        vbr(zero, uint16_t{0});
        if (valid) {
            vlds(flag, valid + r, 0, __cce_simd::BRC_B16);
            vcmps_eq(keep, flag, uint16_t{1}, mask);
        }
        for (int c = 0; c < 4; ++c) {
            vector_bf16 scale, values;
            vlds(scale, sf, 8, __cce_simd::E2B_B16, __cce_simd::POST_UPDATE);
            vector_f4e2m1x2 packed;
            vlds(packed, payload, 64 + (c == 3 ? kRawStride - 256 : 0), __cce_simd::UNPK4_B8, __cce_simd::POST_UPDATE);
            vcvt(values, packed, mask, __cce_simd::PART_P0);
            vmul(values, values, scale, mask);
            vsel(values, values, reinterpret_cast<vector_bf16 &>(zero), keep);
            vsstb(values, dst, store, mask, __cce_simd::POST_UPDATE);
        }
        dst -= 4 * kNzRows * 128 - 16;
    }
}

}  // namespace cce_mixed_mla
#endif
