# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch

from ignition.components.capacity import MAX_CONCURRENCY

from hyperflare_recipes.recipes.deepseek41.bootstrap import _default_parameters
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE


def test_deepseek41_recipe_concurrency_limit_and_zero_verification_rows():
    assert RECIPE.verification_rows == 0
    assert RECIPE.parameters.max_concurrency_limit == MAX_CONCURRENCY
    assert _default_parameters().max_concurrency_limit == MAX_CONCURRENCY
    if MAX_CONCURRENCY >= 128:
        params = DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=128,
            max_concurrency_limit=MAX_CONCURRENCY,
        )
        assert params.max_concurrency == 128
        assert params.max_concurrency_per_rank is None


def test_zero_verification_rows_excludes_phantom_draft_state_rows_from_planning():
    from dataclasses import replace

    spec = RECIPE.parameters.speculation
    assert RECIPE.live_rows(32, spec) == 1 + 32
    assert replace(RECIPE, verification_rows=None).live_rows(32, spec) == 1 + 32 * (1 + spec.draft_tokens)
    if MAX_CONCURRENCY >= 128:
        assert RECIPE.live_rows(128, spec) == 1 + 128
        assert replace(RECIPE, verification_rows=None).live_rows(128, spec) == 1 + 128 * (1 + spec.draft_tokens)


def test_ring_commit_compact_offset_and_tiled_draft_slot_sharing_in_interpreter():
    script = """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.components.ring_commit import _commit
from hyperflare_recipes.components.draft_sampling import _count_slot_sharing

# 1. Verify compact (STAGED_OFFSET=0) and full (STAGED_OFFSET=WINDOW) ring commits write identical bytes.
window, cap, rec, regions, batch = 8, 4, 16, 2, 3
full_staged = torch.randint(1, 250, (regions, batch, (window + cap) * rec), dtype=torch.uint8)
compact_staged = full_staged[:, :, window * rec:].contiguous()
offsets = torch.tensor([0, window * rec], dtype=torch.int64)
rows = torch.tensor([1, 0, 2], dtype=torch.int64)
starts = torch.tensor([6, 0, 3], dtype=torch.int64)
lengths = torch.tensor([4, 3, 2], dtype=torch.int32)
backing_full = torch.zeros((4, regions * window * rec), dtype=torch.uint8)
backing_compact = torch.zeros_like(backing_full)

grid = (min(cap, window), batch, regions)
_commit[grid](
    full_staged, backing_full, offsets, rows, starts, lengths,
    backing_full.stride(0), full_staged.stride(1), full_staged.stride(0),
    rows.stride(0), starts.stride(0), lengths.stride(0),
    WINDOW=window, RECORD=rec, BLOCK=16, STAGED_OFFSET=window,
)
_commit[grid](
    compact_staged, backing_compact, offsets, rows, starts, lengths,
    backing_compact.stride(0), compact_staged.stride(1), compact_staged.stride(0),
    rows.stride(0), starts.stride(0), lengths.stride(0),
    WINDOW=window, RECORD=rec, BLOCK=16, STAGED_OFFSET=0,
)
assert torch.equal(backing_full, backing_compact)
assert torch.all(backing_compact[0] == 0)
assert torch.equal(backing_compact[1, 6 * rec:8 * rec], compact_staged[0, 0, 0:2 * rec])
assert torch.equal(backing_compact[1, 0:2 * rec], compact_staged[0, 0, 2 * rec:4 * rec])

# 2. Verify 64-row tiled _count_slot_sharing across BATCH=128 matches reference semantics.
@triton.jit
def _probe(Slots, Generations, Generation, LiveRows, Out, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    row = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    tl.store(Out + row, _count_slot_sharing(Slots, Generations, Generation, live_rows, slot, CAPACITY, BATCH))

batch_size, capacity = 130, 256
slots = torch.arange(batch_size, dtype=torch.int32)
slots[70] = 5   # duplicate spanning tile boundary (tile 0 and tile 1)
slots[129] = 5  # past live_rows (ignored)
slots[64] = -1  # out-of-range slot (ignored)
generation = torch.ones(capacity, dtype=torch.int64) * 7
req_gen = torch.ones(batch_size, dtype=torch.int64) * 7
req_gen[10] = 6  # generation mismatch (ignored)
slots[10] = 2
live_rows = torch.tensor(129, dtype=torch.int32)
out = torch.empty(batch_size, dtype=torch.int32)
_probe[(batch_size,)](slots, req_gen, generation, live_rows, out, CAPACITY=capacity, BATCH=batch_size)
assert int(out[5]) == 2
assert int(out[70]) == 2
assert int(out[2]) == 1
assert int(out[12]) == 1
assert int(out[64]) == 0
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
