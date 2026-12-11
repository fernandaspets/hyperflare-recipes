# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""L2 batch-row striping in PreparedProbabilityNormalization preserves exact bits."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components.probability_normalization import (
    PreparedProbabilityNormalization,
    _BLOCK,
    _apply,
    _device_l2_bytes,
    _filter,
    _l2_row_strip,
    _maxima,
    _totals,
)

_CUDA_AVAILABLE = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
_CUDA_SKIP = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
_L2_96_MIB = 96 * 1024 * 1024
_VOCAB = 129280


def _unstriped_reference(probabilities: torch.Tensor, params: torch.Tensor,
                         valid: torch.Tensor, *, in_place: bool):
    batch, width, vocabulary = probabilities.shape
    rows = batch * width
    blocks = triton.cdiv(vocabulary, _BLOCK)
    reduce = triton.next_power_of_2(blocks)
    out = probabilities.clone() if in_place else torch.empty_like(probabilities)
    src = out if in_place else probabilities
    out_valid = valid.clone()
    maxima = torch.full((rows, blocks), float("nan"), dtype=torch.float32, device=probabilities.device)
    masses = torch.full_like(maxima, float("nan"))
    totals = torch.full((rows,), float("nan"), dtype=torch.float32, device=probabilities.device)
    grid = (rows, blocks)
    _maxima[grid](src, params, maxima, 0, vocabulary, width, params.stride(0), blocks, _BLOCK)
    _filter[grid](
        src, params, maxima, masses, out, 0,
        vocabulary, width, params.stride(0), blocks, reduce, _BLOCK,
        in_place,
        enable_fp_fusion=False,
    )
    _totals[(rows,)](masses, totals, out_valid, 0, blocks, reduce)
    _apply[grid](out, out_valid, totals, 0, vocabulary, _BLOCK)
    return out, out_valid


def _make_inputs(batch: int, width: int, vocabulary: int, seed: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed)
    probs = torch.rand((batch, width, vocabulary), generator=gen, dtype=torch.float32, device=device)
    flat = probs.view(-1, vocabulary)
    rows = flat.shape[0]
    special_indices = (0, 1, 2, 3, 4, 63, 64, 65, rows - 1)
    for kind, row in enumerate(special_indices):
        if row >= rows:
            continue
        if kind % 6 == 0:
            flat[row, vocabulary // 2] = float("nan")
        elif kind % 6 == 1:
            flat[row, 0] = float("inf")
        elif kind % 6 == 2:
            flat[row, 0] = -float("inf")
        elif kind % 6 == 3:
            flat[row].zero_()
            flat[row, 0] = -0.0
        elif kind % 6 == 4:
            flat[row].fill_(-1.0)
        else:
            flat[row, :4] = torch.tensor([-1.0, -0.0, 0.0, 0.25], device=device)
    params = torch.zeros((batch, 12), dtype=torch.float32, device=device)[:, :6]
    params[:, 0] = 1.0
    min_pattern = torch.tensor([0.0, 0.05, -0.0, 0.5, 1.1, float("nan")], device=device)
    params[:, 2] = min_pattern[torch.arange(batch, device=device) % min_pattern.numel()]
    valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    if rows > 1:
        valid.view(-1)[1] = False
    if rows > 64:
        valid.view(-1)[64] = False
    valid.view(-1)[-1] = (batch % 2 == 1)
    return probs, params, valid


def test_l2_row_strip_sizing():
    assert _device_l2_bytes(torch.device("cpu")) == 0
    assert _l2_row_strip(128, _VOCAB, 4, 0) == 128
    assert _l2_row_strip(0, _VOCAB, 4, _L2_96_MIB) == 0
    assert _l2_row_strip(1, _VOCAB, 4, _L2_96_MIB) == 1
    assert _l2_row_strip(128, _VOCAB, 4, _L2_96_MIB) == 64
    assert _l2_row_strip(48, _VOCAB, 4, _L2_96_MIB) == 48
    assert _l2_row_strip(1024, _VOCAB, 4, _L2_96_MIB) == 64
    assert _l2_row_strip(512, 17, 4, _L2_96_MIB) == 512
    assert _l2_row_strip(16, 64 * 1024 * 1024, 4, _L2_96_MIB) == 1


@_CUDA_SKIP
def test_scratch_sized_to_strip_rows():
    device = torch.device("cuda", 0)
    l2_bytes = _device_l2_bytes(device)
    expected_strip = _l2_row_strip(193, _VOCAB, 4, l2_bytes)
    output = torch.empty((193, 1, _VOCAB), dtype=torch.float32, device=device)
    valid = torch.ones((193, 1), dtype=torch.bool, device=device)
    op = PreparedProbabilityNormalization(output, valid)
    assert op.rows == 193
    assert op.strip_rows == expected_strip
    assert op.maxima.shape == (expected_strip, op.blocks)
    assert op.masses.shape == (expected_strip, op.blocks)
    assert op.totals.shape == (expected_strip,)
    assert expected_strip < 193 or l2_bytes == 0


@_CUDA_SKIP
@pytest.mark.parametrize(
    ("batch", "width"),
    [(1, 1), (64, 1), (65, 1), (96, 1), (128, 1), (193, 1), (32, 3), (1, 8), (8, 8), (11, 8), (16, 8)],
)
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_matches_unstriped_bitwise(batch, width, in_place):
    device = torch.device("cuda", 0)
    probs, params, valid = _make_inputs(batch, width, _VOCAB, seed=1000 + batch * 17 + width, device=device)
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=in_place)
    cand_in = probs.clone()
    cand_out = cand_in if in_place else torch.full_like(probs, float("nan"))
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand_out, cand_valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    returned = op(cand_in, params)
    assert returned is cand_out
    assert torch.equal(cand_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)
    if not in_place:
        assert torch.equal(cand_in.view(torch.int32), probs.view(torch.int32))


@_CUDA_SKIP
@pytest.mark.parametrize("functional_mode", [False, True])
@pytest.mark.parametrize("valid_1d", [False, True])
@torch.no_grad()
def test_striped_functional_1d_valid_and_smaller_batch(functional_mode, valid_1d):
    device = torch.device("cuda", 0)
    probs, params, valid_2d = _make_inputs(130, 1, _VOCAB, seed=2026, device=device)
    valid = valid_2d.view(-1) if valid_1d else valid_2d
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=True)
    cand = probs.clone()
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand, cand_valid)
    if functional_mode:
        op.functional()
        assert op.maxima is None and op.masses is None and op.totals is None
    op.run(cand, params, cand, cand_valid)
    assert torch.equal(cand.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)

    small_probs, small_params, small_valid_2d = _make_inputs(33, 1, _VOCAB, seed=2027, device=device)
    small_valid = small_valid_2d.view(-1) if valid_1d else small_valid_2d
    ref_s_out, ref_s_valid = _unstriped_reference(small_probs, small_params, small_valid, in_place=False)
    got_s_out = torch.full_like(small_probs, float("nan"))
    got_s_valid = small_valid.clone()
    op.run(small_probs, small_params, got_s_out, got_s_valid)
    assert torch.equal(got_s_out.view(torch.int32), ref_s_out.view(torch.int32))
    assert torch.equal(got_s_valid, ref_s_valid)


@_CUDA_SKIP
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_cuda_graph_and_inductor_compile(in_place):
    device = torch.device("cuda", 0)
    probs, params, valid = _make_inputs(130, 1, _VOCAB, seed=3031, device=device)
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=in_place)

    def run_compiled(fn):
        work_in = probs.clone()
        work_out = work_in if in_place else torch.full_like(probs, float("nan"))
        work_valid = valid.clone()
        fn(work_in, params, work_out, work_valid)
        assert torch.equal(work_out.view(torch.int32), ref_out.view(torch.int32))
        assert torch.equal(work_valid, ref_valid)

    buf_out = torch.empty_like(probs)
    buf_valid = torch.empty_like(valid)
    op = PreparedProbabilityNormalization(buf_out, buf_valid)
    compiled = torch.compile(op.run, backend="inductor", dynamic=False, fullgraph=True)
    run_compiled(compiled)

    buf_in = probs.clone()
    graph_out = buf_in if in_place else buf_out
    buf_valid.copy_(valid)
    op.run(buf_in, params, graph_out, buf_valid)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.run(buf_in, params, graph_out, buf_valid)
    buf_in.copy_(probs)
    if not in_place:
        graph_out.fill_(float("nan"))
    buf_valid.copy_(valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(buf_valid, ref_valid)
    graph.reset()
