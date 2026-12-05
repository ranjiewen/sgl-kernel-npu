"""Dual-cache TND addressing, common softmax, tails and stream coverage."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.attention import sparse_flash_attention_tnd

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.006, rtol=0.02),
    "torch.float32": AccuracyStandard(atol=0.003, rtol=0.002),
}
perf_shape = [(64, 2048, 4)]


def generate_data(
    heads=16,
    topk1=33,
    topk2=4,
    *,
    lengths=(2, 0, 3, 1),
    page_size=7,
    return_lse=True,
    kv_len=None,
):
    """Reference-prefill dimensions with synthetic request and page mappings.

    Empty requests, nonidentity page/request mappings and a non-power-of-two
    page size distinguish logical positions from physical cache slots.
    """
    with torch.device("cpu"):
        generator = torch.Generator(device="cpu").manual_seed(20261205)
        batch, tokens, dimension = len(lengths), sum(lengths), 512
        blocks_per_request = max(
            3, ((topk1 if kv_len is None else kv_len) + page_size - 1) // page_size
        )
        blocks = batch * blocks_per_request + 3

        def normal(shape):
            return (torch.randn(shape, generator=generator) * 0.25).bfloat16().npu()

        table = torch.randperm(blocks, generator=generator)[
            : batch * blocks_per_request
        ]
        table = table.reshape(batch, blocks_per_request).int()
        idx1 = torch.randint(
            0, blocks_per_request * page_size, (tokens, topk1), generator=generator
        ).int()
        idx2 = torch.randint(0, 3, (tokens, topk2), generator=generator).int()
        # Holes are masked individually, so valid entries after -1 still count.
        if topk1 >= 3:
            idx1[:, 0] = -1
            idx1[:, 2] = blocks_per_request * page_size
        if topk2 >= 3:
            idx2[:, 0] = -1
            idx2[:, 2] = 3
        cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).int()
        return dict(
            query=normal((tokens, heads, dimension)),
            cache1=normal((blocks, page_size, 1, dimension)),
            cache2=normal((2 * batch + 1, 3, dimension)),
            block_table=table.npu(),
            req_indices=(torch.arange(batch, dtype=torch.int32) * 2 + 1).npu(),
            cache1_topk_indices=idx1.npu(),
            cache2_topk_indices=idx2.npu(),
            cu_seqlen=cu.npu(),
            cache1_seqlens=torch.full(
                (batch,), blocks_per_request * page_size - 2, dtype=torch.int32
            ).npu(),
            softmax_scale=1.0 / math.sqrt(dimension),
            return_softmax_lse=return_lse,
        )


@pytest.mark.parametrize(
    "heads,topk1,topk2",
    [
        (1, 1, 1),
        (7, 31, 4),
        (16, 32, 0),
        (17, 33, 4),
        (32, 65, 3),
        (128, 0, 4),
        (64, 2048, 4),
    ],
)
def test_dual_cache_tnd(heads, topk1, topk2):
    data = generate_data(heads, topk1, topk2)
    executor = check_accuracy(
        sparse_flash_attention_tnd, kwargs=data, standard=STANDARD
    )
    check_performance(
        executor,
        enable_perf=(heads, topk1, topk2) in perf_shape,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "all-invalid",
        "empty-topk",
        "empty-tokens",
        "bad-pages",
        "bad-requests",
        "late-peak",
        "late-first-valid",
        "capacity-length",
    ],
)
def test_dual_cache_tnd_boundaries(mode):
    data = generate_data(topk1=65, topk2=4, lengths=(0, 1, 0, 2, 0))
    if mode == "all-invalid":
        data["cache1_topk_indices"].fill_(-1)
        data["cache2_topk_indices"].fill_(-1)
    elif mode == "empty-topk":
        data = generate_data(topk1=0, topk2=0)
    elif mode == "empty-tokens":
        data = generate_data(lengths=(0, 0, 0))
    elif mode == "bad-pages":
        data["block_table"][:, 0] = -1
        data["block_table"][:, 1] = data["cache1"].shape[0]
    elif mode == "bad-requests":
        data["req_indices"].fill_(data["cache2"].shape[0])
    elif mode == "late-first-valid":
        data["cache1_topk_indices"].fill_(-1)
    elif mode == "capacity-length":
        data["cache1_seqlens"] = None
    else:
        # The first tiles have low logits; the final cache2 tile dominates.
        # A first-tile fixed-reference exponential would overflow here.
        data["query"].fill_(1)
        data["cache1"].fill_(-16)
        data["cache2"].fill_(16)
    executor = check_accuracy(
        sparse_flash_attention_tnd, kwargs=data, standard=STANDARD
    )
    out, lse = executor()
    if mode in ("all-invalid", "empty-topk"):
        assert torch.count_nonzero(out).item() == 0
        assert torch.isneginf(lse).all()


def test_dual_cache_tnd_joint_softmax():
    """One key per cache: the answer is the mean, with log(2) mass."""
    require_test_impl(sparse_flash_attention_tnd, "cce")
    data = generate_data(heads=17, topk1=1, topk2=1)
    data["query"].zero_()
    data["cache1"].fill_(2)
    data["cache2"].fill_(6)
    data["cache1_topk_indices"].zero_()
    data["cache2_topk_indices"].fill_(2)
    out, lse = sparse_flash_attention_tnd(**data, impl="cce")
    torch.testing.assert_close(out, torch.full_like(out, 4), atol=0, rtol=0)
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(2)), atol=1e-5, rtol=1e-5
    )


def test_dual_cache_tnd_duplicates_and_3d_indices():
    data = generate_data(topk1=33, topk2=33, return_lse=False)
    # Repeated candidates retain mass; no de-duplication across either source.
    data["cache1_topk_indices"].fill_(0)
    data["cache2_topk_indices"].fill_(2)
    for name in ("cache1_topk_indices", "cache2_topk_indices"):
        data[name] = data[name].unsqueeze(1)
    check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)


@pytest.mark.extra_checks
def test_dual_cache_tnd_nondefault_stream():
    require_test_impl(sparse_flash_attention_tnd, "cce")
    data = generate_data(heads=17)
    data["attn_sink"] = torch.linspace(
        -1, 1, 17, device=data["query"].device, dtype=torch.float32
    )
    expected = sparse_flash_attention_tnd(**data, impl="torch_native")
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    producer.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(producer):
        temporary = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in data.items()
        }
    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        actual = sparse_flash_attention_tnd(**temporary, impl="cce")
        del temporary
    # Try to reuse producer allocations while the consumer still reads them.
    with torch.npu.stream(producer):
        pressure = [torch.full_like(data["cache1"], float("nan")) for _ in range(4)]
    torch.npu.current_stream().wait_stream(consumer)
    assert_accuracy(actual, expected, STANDARD)
    del pressure


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "invalid", ["dtype", "strides", "cu-shape", "req-shape", "head-dim", "grad"]
)
def test_dual_cache_tnd_validation(invalid):
    require_test_impl(sparse_flash_attention_tnd, "cce")
    data = generate_data()
    if invalid == "dtype":
        data["cache2"] = data["cache2"].float()
    elif invalid == "strides":
        data["cache2"] = data["cache2"].transpose(0, 1).contiguous().transpose(0, 1)
    elif invalid == "cu-shape":
        data["cu_seqlen"] = data["cu_seqlen"][1:]
    elif invalid == "req-shape":
        data["req_indices"] = data["req_indices"].unsqueeze(1)
    elif invalid == "head-dim":
        data["query"] = data["query"][..., :64].contiguous()
    else:
        data["query"].requires_grad_(True)
    with pytest.raises((RuntimeError, ValueError)):
        sparse_flash_attention_tnd(**data, impl="cce")


@pytest.mark.parametrize(
    "batch,seq,heads",
    [
        (1, 1, 1),
        (4, 1, 7),
        (8, 4, 16),
        (16, 1, 17),
        (32, 4, 32),
        (56, 1, 64),
        (56, 4, 128),
        (64, 1, 64),
        (128, 1, 128),
        (4, 16, 17),
        (2, 64, 32),
    ],
)
def test_sequence_batch_heads(batch, seq, heads):
    lengths = tuple(seq if i % 5 != 2 else 0 for i in range(batch))
    data = generate_data(heads=heads, topk1=65, lengths=lengths, page_size=128)
    check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("seq,heads", [(1024, 7), (8192, 16)])
def test_long_sparse_prefill(seq, heads):
    data = generate_data(
        heads=heads, topk1=65, lengths=(seq, 0, seq // 2), page_size=128, kv_len=seq
    )
    require_test_impl(sparse_flash_attention_tnd, "cce")
    actual = sparse_flash_attention_tnd(**data, impl="cce")
    # Run the full packed query, independently check first/middle/last tokens
    # of each nonempty request without an O(T) sequence of eager host syncs.
    rows = [0, seq // 2, seq - 1, seq, seq + seq // 4, seq + seq // 2 - 1]
    selected = torch.tensor(rows, dtype=torch.int64, device=data["query"].device)
    ref_data = dict(data)
    for key in ("query", "cache1_topk_indices", "cache2_topk_indices"):
        ref_data[key] = data[key].index_select(0, selected)
    ref_data["cu_seqlen"] = torch.tensor(
        [0, 3, 3, 6], dtype=torch.int32, device=selected.device
    )
    expected = sparse_flash_attention_tnd(**ref_data, impl="torch_native")
    assert_accuracy(
        tuple(x.index_select(0, selected) for x in actual), expected, STANDARD
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "topk1,topk2,kv_len",
    [(4096, 4, None), (4097, 4, None), (33, 129, None), (33, 4, 8193)],
    ids=[
        "metadata-capacity",
        "index-fallback",
        "extra-index-fallback",
        "table-fallback",
    ],
)
def test_metadata_capacity(topk1, topk2, kv_len):
    data = generate_data(
        heads=17, topk1=topk1, topk2=topk2, lengths=(1,), kv_len=kv_len
    )
    check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)


@pytest.mark.parametrize("bm", [None, 16, 32, 64])
@pytest.mark.parametrize(
    "mode", ["finite", "disabled", "sink-only", "late-sink", "empty-topk"]
)
@pytest.mark.parametrize("heads", [17, 128])
def test_sink_and_bm(bm, mode, heads):
    data = generate_data(heads=heads, topk1=65, topk2=3, lengths=(1, 0, 2))
    data["bm"] = bm
    data["attn_sink"] = torch.linspace(
        -2, 2, heads, device=data["query"].device, dtype=torch.float32
    )
    if mode == "empty-topk":
        for key in ("cache1_topk_indices", "cache2_topk_indices"):
            data[key] = data[key].new_empty((data["query"].shape[0], 0))
    elif mode == "disabled":
        data["attn_sink"].fill_(float("-inf"))
    elif mode == "sink-only":
        data["cache1_topk_indices"].fill_(-1)
        data["cache2_topk_indices"].fill_(-1)
    elif mode == "late-sink":
        data["attn_sink"].fill_(1000)
    check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)


@pytest.mark.parametrize("invalid", ["sink-dtype", "sink-shape", "old-cache2", "bm"])
def test_sink_bm_validation(invalid):
    require_test_impl(sparse_flash_attention_tnd, "cce")
    data = generate_data()
    if invalid == "sink-dtype":
        data["attn_sink"] = torch.zeros(
            16, dtype=torch.bfloat16, device=data["query"].device
        )
    elif invalid == "sink-shape":
        data["attn_sink"] = torch.zeros(
            15, dtype=torch.float32, device=data["query"].device
        )
    elif invalid == "old-cache2":
        data["cache2"] = torch.zeros(
            data["cache2"].shape[0],
            4,
            512,
            dtype=torch.bfloat16,
            device=data["query"].device,
        )
    else:
        data["bm"] = 8
    with pytest.raises((RuntimeError, ValueError)):
        sparse_flash_attention_tnd(**data, impl="cce")


@pytest.mark.parametrize("topk1", [1021, 1024, 1025])
@pytest.mark.parametrize("bm", [16, 32, 64])
@pytest.mark.parametrize("sink", [False, True])
def test_cache2_tail_joint_mass(topk1, bm, sink):
    data = generate_data(heads=65, topk1=topk1, topk2=3, lengths=(1, 0, 1))
    data["bm"] = bm
    data["query"].zero_()
    data["cache1"].fill_(2)
    data["cache1_topk_indices"].zero_()
    for slot, value in enumerate((4, 8, 16)):
        data["cache2"][:, slot].fill_(value)
    data["cache2_topk_indices"] = (
        torch.arange(3, dtype=torch.int32, device=data["query"].device)
        .expand(2, 3)
        .contiguous()
    )
    if sink:
        data["attn_sink"] = torch.zeros(
            65, dtype=torch.float32, device=data["query"].device
        )
    execute = check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)
    out, lse = execute()
    mass = topk1 + 3 + int(sink)
    torch.testing.assert_close(
        out, torch.full_like(out, (2 * topk1 + 28) / mass), atol=0.006, rtol=0.02
    )
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(mass)), atol=0.003, rtol=0.002
    )


@pytest.mark.parametrize("bm", [16, 32, 64])
@pytest.mark.parametrize("sink", [False, True])
def test_multiple_rescale_with_cache2_tail(bm, sink):
    data = generate_data(heads=17, topk1=129, topk2=3, lengths=(1,), page_size=128)
    device = data["query"].device
    data["query"].fill_(1)
    data["softmax_scale"] = 1.0 / 512
    data["bm"] = bm
    positions = torch.arange(129, dtype=torch.int64, device=device)
    pages = data["block_table"][0, positions // 128].long()
    values = ((positions // 32 - 2) * 7).to(torch.bfloat16)
    data["cache1"][pages, positions % 128, 0, :] = values[:, None].expand(-1, 512)
    data["cache1_topk_indices"] = positions.int().unsqueeze(0)
    data["cache2"].fill_(14)
    data["cache2_topk_indices"] = torch.arange(
        3, dtype=torch.int32, device=device
    ).unsqueeze(0)
    if sink:
        data["attn_sink"] = torch.linspace(
            -7, 14, 17, dtype=torch.float32, device=device
        )
    check_accuracy(sparse_flash_attention_tnd, kwargs=data, standard=STANDARD)
