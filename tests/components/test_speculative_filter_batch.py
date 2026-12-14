# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components import speculation
from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
from ignition.components.sampling import DeviceRequestState, RUNNING


def _make_state(capacity: int, vocab: int) -> DeviceRequestState:
    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=capacity)
    state.status.fill_(RUNNING)
    state.generation.fill_(3)
    state.top_k.fill_(vocab)
    state.parameters[:, 0] = 1.0  # temperature
    state.parameters[:, 1] = 1.0  # top_p
    state.parameters[:, 2] = 0.0  # min_p
    state.parameters[:, 3] = 1.0  # repetition_penalty
    state.parameters[:, 4] = 0.0  # presence_penalty
    state.parameters[:, 5] = 0.0  # frequency_penalty
    return state


def test_filter_batch_layout_validation_and_shrink(monkeypatch):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: rows * 16)
    full = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128)
    chunked = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128, filter_batch=32)
    assert full["scores"] == ((128, 8, 128), torch.float32)
    assert chunked["scores"] == ((32, 8, 128), torch.float32)
    assert chunked["probabilities"] == full["probabilities"]
    assert chunked["top_p_workspace"] == ((32 * 8 * 16,), torch.uint8)

    with pytest.raises(ValueError, match="filter_batch must be a positive integer"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, filter_batch=0)
    with pytest.raises(ValueError, match="cannot both slice below full geometry"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, chunk_width=2, filter_batch=4)


@pytest.mark.parametrize("reuses_scores", [True, False])
def test_filter_batch_matches_full_batch_with_tail_slice(monkeypatch, reuses_scores):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: max(64, rows * 16))
    batch, width, vocab = 8, 4, 32
    torch.manual_seed(42)
    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    state = _make_state(capacity=16, vocab=vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)

    def fake_filter(scores_flat, top_k, top_p, row_states, softmax_ws, out_flat, top_p_ws):
        probs = torch.softmax(scores_flat, dim=-1)
        out_flat.copy_(probs)
        if reuses_scores:
            scores_flat.copy_(probs)

    def run_case(filter_batch):
        op = PreparedSpeculativeDistributions(
            logits.clone(), state, slots, generations, live_rows, candidates,
            filter_batch=filter_batch,
        )
        op._prepared = True
        op.library_scratch = (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
        calls = []
        orig_prepare = op._prepare_scores

        def counted_prepare(*args, **kwargs):
            calls.append(kwargs.get("scores_out") is not None)
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(op, "_prepare_scores", counted_prepare)
        chunk_rows = []

        def counted_filter(scores_flat, *rest):
            chunk_rows.append(scores_flat.shape[0])
            return fake_filter(scores_flat, *rest)

        monkeypatch.setattr(
            op.normalization,
            "run",
            lambda src, params, dst, valid: dst.copy_(
                torch.where(valid[:, :, None], src / src.sum(dim=-1, keepdim=True), 0.0)
            ),
        )
        scratch = {name: getattr(op, name) for name in op.layout}
        out = op._run(scratch, logits.clone(), counted_filter, reuses_scores=reuses_scores)
        return out.clone(), calls, chunk_rows

    ref, ref_calls, ref_chunks = run_case(None)
    got, got_calls, got_chunks = run_case(3)
    assert ref_calls == [False]
    assert got_calls == [True]
    assert ref_chunks == [batch * width]
    assert got_chunks == [3 * width, 3 * width, 2 * width]
    assert torch.equal(got, ref)


def test_tiled_markov_row_live_across_tile_boundary_in_interpreter():
    script = """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.components.markov_sampling import _row_live

@triton.jit
def _probe(Slots, Generations, LiveRows, Generation, Status, Out,
           CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr):
    row = tl.program_id(0)
    live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    tl.store(Out + row, live.to(tl.int32))

batch, cap, running = 130, 256, 1
slots = torch.arange(batch, dtype=torch.int32)
slots[70] = 5    # duplicate across 64-row tile boundary
slots[129] = 5   # past live_rows (ignored)
slots[10] = 2
generation = torch.full((cap,), 9, dtype=torch.int64)
req_gen = torch.full((batch,), 9, dtype=torch.int64)
req_gen[10] = 8  # stale generation (ignored)
status = torch.full((cap,), running, dtype=torch.int32)
live_rows = torch.tensor(129, dtype=torch.int32)
out = torch.empty(batch, dtype=torch.int32)
_probe[(batch,)](slots, req_gen, live_rows, generation, status, out, CAPACITY=cap, BATCH=batch, RUNNING=running)
assert int(out[5]) == 0
assert int(out[70]) == 0
assert int(out[2]) == 1
assert int(out[10]) == 0
assert int(out[12]) == 1
assert int(out[128]) == 1
assert int(out[129]) == 0
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_filter_probabilities_falls_back_when_softmax_out_unavailable(monkeypatch):
    """Mirror test_bootstrap_construction's stubbed FlashInfer environment (no softmax_out op)."""
    from types import SimpleNamespace
    from flashinfer import sampling as fi_sampling
    from hyperflare_recipes.components import speculation as spec_mod

    monkeypatch.setattr(
        fi_sampling,
        "get_sampling_module",
        lambda: SimpleNamespace(softmax=lambda workspace, tensor, *a: torch.empty_like(tensor)),
    )
    assert spec_mod._supports_flashinfer_softmax_out(torch.device("cpu")) is False
    if not hasattr(torch.ops.flashinfer, "softmax_out"):
        assert spec_mod._supports_flashinfer_softmax_out(torch.device("cuda")) is False

    seen = {}
    op = object.__new__(spec_mod.PreparedSpeculativeDistributions)

    def _fake_run(scratch, logits, filter_fn, *, reuses_scores=False, **kwargs):
        seen["filter_fn"] = filter_fn
        seen["reuses_scores"] = reuses_scores
        return "ok"

    op._run = _fake_run
    monkeypatch.setattr(spec_mod, "_supports_flashinfer_softmax_out", lambda _dev: False)
    assert op.run({}, torch.empty((2, 2, 8))) == "ok"
    assert seen["filter_fn"] is spec_mod.filter_probabilities_out
    assert seen["reuses_scores"] is False
