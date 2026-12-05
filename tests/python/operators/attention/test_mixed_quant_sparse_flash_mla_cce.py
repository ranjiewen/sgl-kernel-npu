"""Explicit V4.1 dual-cache CCE accuracy, scheduling and performance."""

import ctypes

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.attention import mixed_quant_sparse_flash_mla

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_distinct_impls
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.003, rtol=0.02),
    "torch.float32": AccuracyStandard(atol=0.003, rtol=0.002),
}
perf_shape = [(64, True), (128, True)]


def cube_cores():
    runtime = ctypes.CDLL("libascendcl.so")
    fn = runtime.aclrtGetDeviceInfo
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    result = ctypes.c_int64()
    # ACL_DEV_ATTR_CUBE_CORE_NUM in the supported dav-3510 SDK.
    assert fn(torch.npu.current_device(), 102, ctypes.byref(result)) == 0
    assert result.value > 0
    return result.value


def generate_data(batch=1, heads=64, seq=4, *, fp4=True, main_topk=128, extra_topk=512):
    """V4.1 decode geometry; both byte ABIs restore exactly the same BF16 KV.

    The merged cache is an AscendC geometry baseline, whose FP32 per-128
    scales differ from the dual cache's E8M0/E4M3 scale representation.
    """
    with torch.device("cpu"):
        generator = torch.Generator(device="cpu").manual_seed(109)
        tokens, page = batch * seq, 128
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        code = torch.randint(
            0, 16, (batch, 2304, 512), generator=generator, dtype=torch.uint8
        )
        value = levels[(code & 7).long()] * torch.where(code < 8, 1.0, -1.0)
        payload = value.to(torch.float8_e4m3fn).view(torch.uint8)
        exponent = torch.randint(-6, -1, (batch, 2304, 4), generator=generator)
        scale = 2.0**exponent
        original = torch.cat(
            (
                payload[:, :256],
                (exponent[:, :256] + 127).byte().repeat_interleave(4, -1),
            ),
            -1,
        )
        if fp4:
            compressed_payload = code[:, 256:, 0::2] | (code[:, 256:, 1::2] << 4)
            compressed_scale = (
                scale[:, 256:]
                .repeat_interleave(8, -1)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
        else:
            compressed_payload = payload[:, 256:]
            compressed_scale = (exponent[:, 256:] + 127).byte().repeat_interleave(4, -1)
        compressed = torch.cat((compressed_payload, compressed_scale), -1)
        native = torch.cat((payload, scale.contiguous().view(torch.uint8)), -1)
        q = (torch.randn(batch, seq, heads, 512, generator=generator) * 0.1).bfloat16()
        main_indices = torch.empty(tokens, 1, main_topk, dtype=torch.int32)
        extra_indices = torch.empty(tokens, 1, extra_topk, dtype=torch.int32)
        for t in range(tokens):
            main_indices[t, 0] = torch.randperm(256, generator=generator)[:main_topk]
            extra_indices[t, 0] = torch.randperm(2048, generator=generator)[:extra_topk]
        merged_indices = torch.cat((main_indices, extra_indices + 256), -1)
        data = dict(
            q=q.npu(),
            ori_kv=original.reshape(batch * 2, page, 1, 528).npu(),
            cmp_kv=compressed.reshape(batch * 16, page, 1, compressed.shape[-1]).npu(),
            ori_sparse_indices=main_indices.npu(),
            cmp_sparse_indices=extra_indices.npu(),
            ori_block_table=torch.arange(batch * 2, dtype=torch.int32)
            .reshape(batch, 2)
            .npu(),
            cmp_block_table=torch.arange(batch * 16, dtype=torch.int32)
            .reshape(batch, 16)
            .npu(),
            seqused_ori_kv=torch.full((batch,), 256, dtype=torch.int32).npu(),
            seqused_cmp_kv=torch.full((batch,), 2048, dtype=torch.int32).npu(),
            layout_q="BSND",
            layout_kv="PA_BBND",
            ori_mask_mode=0,
            cmp_mask_mode=0,
            cmp_ratio=1,
            softmax_scale=512**-0.5,
            return_softmax_lse=True,
        )
        native_data = dict(
            query=data["q"].reshape(tokens, heads, 512),
            query_rope=torch.empty(
                tokens, heads, 0, dtype=torch.bfloat16, device=data["q"].device
            ),
            packed_kv=native.reshape(batch * 18, page, 1, 528).npu(),
            sparse_indices=merged_indices.npu(),
            block_table=torch.arange(batch * 18, dtype=torch.int32)
            .reshape(batch, 18)
            .npu(),
            actual_seq_lengths_query=(
                torch.arange(1, batch + 1, dtype=torch.int32) * seq
            ).npu(),
            actual_seq_lengths_kv=torch.full((batch,), 2304, dtype=torch.int32).npu(),
            scale_value=512**-0.5,
        )
        return data, native_data


@pytest.mark.parametrize(
    "heads,fp4",
    [(64, False), (64, True), (128, True)],
    ids=["h64-fp8-fp8", "h64-fp8-fp4", "h128-fp8-fp4"],
)
def test_dual_cache_core_aligned(heads, fp4):
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(2 * cube_cores(), heads, fp4=fp4)
    executor = check_accuracy(
        mixed_quant_sparse_flash_mla,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=STANDARD,
    )
    check_performance(executor, enable_perf=(heads, fp4) in perf_shape)


@pytest.mark.parametrize("batch", [1, 29], ids=["underfilled", "tail-jobs"])
@pytest.mark.parametrize("sink", [False, True], ids=["empty-row", "sink-only-row"])
def test_dual_cache_masked_tails(batch, sink):
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(batch, 128, seq=1, main_topk=70, extra_topk=100)
    data["ori_sparse_indices"][0].fill_(-1)
    data["cmp_sparse_indices"][0].fill_(-1)
    data["ori_sparse_indices"][0, 0, ::2] = 2147483647
    data["cmp_sparse_indices"][0, 0, ::2] = 2147483647
    for indices in (data["ori_sparse_indices"], data["cmp_sparse_indices"]):
        indices.masked_fill_(indices == 0, -1)
    # Unselected/fallback rows may contain NaNs. Invalid probabilities must
    # not expose them to PV as 0 * NaN.
    data["ori_kv"][0, 0, 0, :512].fill_(127)
    data["cmp_kv"][0, 0, 0, 256:].fill_(127)
    if sink:
        data["sinks"] = torch.linspace(-0.3, 0.3, 128, device=data["q"].device)
    data["ori_topk_length"] = torch.full(
        (batch, 1), 67, dtype=torch.int32, device=data["q"].device
    )
    data["cmp_topk_length"] = torch.full(
        (batch, 1), 93, dtype=torch.int32, device=data["q"].device
    )
    check_accuracy(
        mixed_quant_sparse_flash_mla,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=STANDARD,
    )


def test_dual_cache_tnd_rescale_and_stream():
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(2, 64, seq=3, main_topk=64, extra_topk=64)
    data["q"] = data["q"].reshape(6, 64, 512)
    data["cu_seqlens_q"] = torch.tensor(
        [0, 1, 6], dtype=torch.int32, device=data["q"].device
    )
    data["layout_q"] = "TND"
    # First tile logits are -sqrt(512), last tile logits +sqrt(512):
    # this deterministically exercises rescaling immediately before drain.
    data["q"].fill_(1)
    data["ori_kv"][..., :512].fill_(0xB8)  # E4M3 -1.
    data["ori_kv"][..., 512:].fill_(127)  # E8M0 scale 1.
    data["cmp_kv"][..., :256].fill_(0x22)  # Two E2M1 +1 values.
    data["cmp_kv"][..., 256:].fill_(0x38)  # E4M3 scale 1.
    producer = torch.npu.current_stream()
    consumer = torch.npu.Stream()
    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        data["q"] = data["q"].clone()
        executor = check_accuracy(
            mixed_quant_sparse_flash_mla,
            kwargs=data,
            impl="cce",
            impl_ref="torch_native",
            standard=STANDARD,
        )
        result = executor()
        del data
        pressure = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="npu")
        pressure.zero_()
    producer.wait_stream(consumer)
    assert torch.isfinite(result[0]).all()


def test_dual_cache_rejects_unsupported_modes():
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(seq=1)
    with pytest.raises(ValueError, match="ori_mask_mode"):
        mixed_quant_sparse_flash_mla(**{**data, "ori_mask_mode": 4}, impl="cce")
    with pytest.raises(RuntimeError, match="528B"):
        mixed_quant_sparse_flash_mla(
            **{**data, "ori_kv": data["ori_kv"][..., :288].contiguous()}, impl="cce"
        )


@pytest.mark.parametrize("return_lse", [False, True])
def test_original_cache_only(return_lse):
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(seq=1)
    for key in ("cmp_kv", "cmp_block_table", "cmp_sparse_indices", "seqused_cmp_kv"):
        data.pop(key)
    data["return_softmax_lse"] = return_lse
    data["metadata"] = None
    check_accuracy(
        mixed_quant_sparse_flash_mla,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=STANDARD,
    )


@pytest.mark.parametrize("mode", ["page96", "wide-table"])
def test_index_resolution_fallback(mode):
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(seq=2)
    for prefix in ("ori", "cmp"):
        cache, table = data[f"{prefix}_kv"], data[f"{prefix}_block_table"]
        if mode == "page96":
            rows = cache.reshape(-1, cache.shape[-1])
            pages = (rows.shape[0] + 95) // 96
            padded = torch.zeros(
                pages * 96, rows.shape[-1], dtype=cache.dtype, device=cache.device
            )
            padded[: rows.shape[0]].copy_(rows)
            data[f"{prefix}_kv"] = padded.reshape(pages, 96, 1, rows.shape[-1])
            data[f"{prefix}_block_table"] = torch.arange(
                pages, dtype=torch.int32, device=cache.device
            ).reshape(1, -1)
        else:
            padded = torch.zeros(1, 80, dtype=torch.int32, device=table.device)
            padded[:, : table.shape[1]].copy_(table)
            data[f"{prefix}_block_table"] = padded
    check_accuracy(
        mixed_quant_sparse_flash_mla,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=STANDARD,
    )


@pytest.mark.parametrize(
    "extra_topk",
    [640, 768],
    ids=["resident-metadata-capacity", "metadata-capacity-fallback"],
)
def test_metadata_capacity(extra_topk):
    require_distinct_impls(mixed_quant_sparse_flash_mla, "cce", "torch_native")
    data, _ = generate_data(seq=2, main_topk=128, extra_topk=extra_topk)
    check_accuracy(
        mixed_quant_sparse_flash_mla,
        kwargs=data,
        impl="cce",
        impl_ref="torch_native",
        standard=STANDARD,
    )
