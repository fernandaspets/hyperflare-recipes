# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 end-to-end 0-ULP parity for DeepSeek V4.1 interleaved [pages, 113920] KV slabs."""

from __future__ import annotations

import os

import pytest
import torch

from b12x.preparation import PreparationSession
from b12x.preparation.types import require_prepared
from ignition.components.sampling import DeviceRequestState
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands

from hyperflare_recipes.components.compressed_mla import (
    PreparedCompressedCacheWriter,
    PreparedCompressedMLA,
)
from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
from hyperflare_recipes.fixtures import compressed_mla as mla_fixture
from hyperflare_recipes.fixtures import mxfp4_indexer as indexer_fixture
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    INTERLEAVED_KV_SLAB_NAME,
    PAGE_TOKENS,
)

requires_cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _mxfp4_quantize(value: torch.Tensor) -> torch.Tensor:
    groups = value.float().reshape(*value.shape[:-1], 4, 32)
    maximum = groups.abs().amax(-1).clamp_min(6 * 2.0**-126)
    bits = (maximum / 6).contiguous().view(torch.int32)
    scale_bytes = ((bits >> 23) + ((bits & 0x7FFFFF) != 0)).to(torch.uint8)
    scale = (scale_bytes.int() << 23).view(torch.float32)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=value.device)
    even_first = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=value.device)
    nearest = ((groups / scale[..., None]).abs()[..., None] - levels[even_first]).abs().argmin(-1)
    magnitude = levels[even_first[nearest]] * scale[..., None]
    return torch.where(torch.signbit(groups), -magnitude, magnitude).bfloat16().reshape_as(value)


def _reference_indexer_scores(query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q, k = _mxfp4_quantize(query), _mxfp4_quantize(keys)
    dot = torch.einsum("rhd,kd->rhk", q, k)
    return (dot.relu() * weights[..., None]).float().sum(dim=1).bfloat16().float()


def _dsv41_config() -> ModelConfig:
    from hyperflare_recipes.recipes.deepseek41.config import DRAFT_DEFAULT_TOP_K

    return ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "vocab_size": 129_280,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 8,
            "dspark_noise_token_id": 129279,
            "dspark_target_layer_ids": [14, 24, 38],
            "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": DRAFT_DEFAULT_TOP_K,
        },
        {},
    )


@requires_cuda
def test_interleaved_state_transfer_snapshot_restore_0ulp_and_cudagraph():
    device = torch.device("cuda:0")
    cfg = _dsv41_config()
    capacity, slots, pages, width = 4, 10, 8, 16
    torch.manual_seed(41113920)

    pool_8p = ContinuationPool.allocate(cfg, slots, pages, device, dspark=True)
    pool_il = ContinuationPool.allocate(cfg, slots, pages, device, dspark=True, interleaved_kv_pages=True)
    assert pool_il.layout.row_bytes == pool_8p.layout.row_bytes

    # Populate identical random state rows and all 8 KV planes into both pools.
    row_data = torch.randint(0, 256, (slots, pool_8p.layout.row_bytes), dtype=torch.uint8, device=device)
    pool_8p.backing.copy_(row_data)
    pool_il.backing.copy_(row_data)
    for name in pool_8p.pages:
        plane_bytes = torch.randint(0, 256, pool_8p.pages[name].shape, dtype=torch.uint8, device=device)
        pool_8p.pages[name].copy_(plane_bytes)
        pool_il.pages[name].copy_(plane_bytes)

    def _build_transfer(pool):
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=capacity)
        commands = StateCommands.allocate(device, capacity=capacity)
        tables = torch.full((capacity, width), -1, dtype=torch.int32, device=device)
        state_rows = torch.zeros((capacity, 8), dtype=torch.int64, device=device)
        transfer = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=tuple(pool.partial_pages()),
            page_tokens=PAGE_TOKENS,
            state_rows=state_rows,
            requests=requests,
        )
        transfer.prepare()
        return requests, commands, tables, state_rows, transfer

    req_8p, cmd_8p, tbl_8p, sr_8p, xfer_8p = _build_transfer(pool_8p)
    req_il, cmd_il, tbl_il, sr_il, xfer_il = _build_transfer(pool_il)

    # Interleaved slab collapses 4 per-size _copy_pages launches into 1 contiguous launch.
    assert len(xfer_8p.page_args) == 4
    assert len(xfer_il.page_args) == 1
    assert xfer_il.pages[0][0] == INTERLEAVED_KV_SLAB_NAME

    # Snapshot live request slot 0 (live row 1 -> snapshot row 5) at partial tail page 2 (consumed=201).
    endpoint = PAGE_TOKENS + 73
    for req, cmd, tbl, sr, xfer in (
        (req_8p, cmd_8p, tbl_8p, sr_8p, xfer_8p),
        (req_il, cmd_il, tbl_il, sr_il, xfer_il),
    ):
        req.consumed_tokens[0] = endpoint
        sr[0, 0] = 1
        tbl[0, 0] = 0
        tbl[0, 1] = 2
        cmd.request_slots[0] = 0
        cmd.source_slots[0] = 1
        cmd.destination_slots[0] = 5
        cmd.operation[0] = 0
        cmd.expected_consumed[0] = endpoint
        cmd.num_ops[0] = 1
        xfer.validate()
        xfer.apply()
    torch.cuda.synchronize()

    assert cmd_8p.errors[0].item() == 0
    assert cmd_il.errors[0].item() == 0
    # Snapshot continuation row (including saved partial KV page bytes) is bit-for-bit equal.
    assert torch.equal(pool_il.backing[5], pool_8p.backing[5])

    # Restore snapshot row 5 into fresh live row 2 / slot 1 with fresh tail physical page 6,
    # captured and replayed inside a CUDA graph on the interleaved pool.
    for pool in (pool_8p, pool_il):
        pool.backing[2].zero_()
        for view in pool.pages.values():
            view[6].fill_(0xA5)
    for req, cmd, tbl, sr in (
        (req_8p, cmd_8p, tbl_8p, sr_8p),
        (req_il, cmd_il, tbl_il, sr_il),
    ):
        pool = pool_8p if req is req_8p else pool_il
        pool.region("consumed_tokens")[5, 0] = endpoint
        sr[1, 0] = 2
        tbl[1, 0] = 0
        tbl[1, 1] = 6
        cmd.request_slots[0] = 1
        cmd.source_slots[0] = 5
        cmd.destination_slots[0] = 2
        cmd.operation[0] = 0
        cmd.expected_consumed[0] = endpoint
        cmd.num_ops[0] = 1

    xfer_8p.validate()
    xfer_8p.apply()

    # Warm up, capture, poison, and replay restore graph on interleaved pool.
    xfer_il.validate()
    xfer_il.apply()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        xfer_il.validate()
        xfer_il.apply()
    pool_il.backing[2].zero_()
    pool_il.kv_slab[6].fill_(0x5A)
    graph.replay()
    torch.cuda.synchronize()

    assert cmd_8p.errors[0].item() == 0
    assert cmd_il.errors[0].item() == 0
    assert torch.equal(pool_il.backing[2], pool_8p.backing[2])
    for name in pool_8p.pages:
        assert torch.equal(pool_il.pages[name][6], pool_8p.pages[name][6]), f"mismatch on restored {name}"
        assert torch.equal(pool_il.pages[name][6], pool_8p.pages[name][2]), f"restored != original on {name}"


@requires_cuda
@pytest.mark.parametrize("layer,ratio", [(2, 2), (20, 1)])
def test_interleaved_pool_writer_indexer_mla_and_fixtures_0ulp_sm120(layer, ratio):
    device = torch.device("cuda:0")
    cfg = _dsv41_config()
    page_size = PAGE_TOKENS // ratio
    num_pages = 8
    blocks = 6
    batch = 2
    q_heads = 16
    index_heads = 64
    torch.manual_seed(4100 + layer)

    pool_8p = ContinuationPool.allocate(cfg, 4, num_pages, device)
    pool_il = ContinuationPool.allocate(cfg, 4, num_pages, device, interleaved_kv_pages=True)
    # Seed non-zero sentinels on sibling planes of the interleaved slab to prove zero cross-plane overwrite.
    for p in pool_il.page_planes:
        pool_il.pages[p.name].fill_(0x3C)
    sentinel_before = {
        p.name: pool_il.pages[p.name].clone()
        for p in pool_il.page_planes
        if not p.name.startswith(f"layer{layer}.")
    }

    latent_name = f"layer{layer}.latent_page"
    index_name = f"layer{layer}.index_page"
    assert pool_il.pages[latent_name].stride() == (113_920, 1)
    assert pool_il.pages[index_name].stride() == (113_920, 1)

    total_kv_rows = blocks * page_size
    kv_values = torch.randn((total_kv_rows, 512), dtype=torch.bfloat16, device=device) * 0.25
    index_keys = torch.randn((total_kv_rows, 128), dtype=torch.bfloat16, device=device) * 0.25
    # Write into non-identity page order to exercise stride * page_id arithmetic.
    page_order = torch.tensor([5, 1, 7, 2, 0, 4], dtype=torch.int32, device=device)
    slot_mapping = (
        page_order[:, None].to(torch.int64) * page_size
        + torch.arange(page_size, dtype=torch.int64, device=device)[None, :]
    ).reshape(-1).contiguous()

    # Window cache for compressed MLA (identical across both pools).
    swa_values = torch.randn((PAGE_TOKENS, 512), dtype=torch.bfloat16, device=device) * 0.25
    swa_slots = torch.arange(PAGE_TOKENS, dtype=torch.int64, device=device)

    # Indexer & MLA queries for batch=2 decode.
    q_index = torch.randn((batch, index_heads, 128), dtype=torch.bfloat16, device=device) * 0.25
    q_weights = torch.randn((batch, index_heads), dtype=torch.bfloat16, device=device) * 0.1
    page_table = torch.stack([page_order, page_order.flip(0)], dim=0).contiguous()
    cache_lengths = torch.tensor([total_kv_rows, total_kv_rows - 17], dtype=torch.int32, device=device)
    active_width = torch.tensor([total_kv_rows], dtype=torch.int32, device=device)

    q_mla = torch.randn((batch, q_heads, 512), dtype=torch.bfloat16, device=device) * 0.25
    swa_indices = torch.arange(PAGE_TOKENS, dtype=torch.int32, device=device)[None, :].expand(batch, -1).contiguous()
    swa_lengths = torch.full((batch,), PAGE_TOKENS, dtype=torch.int32, device=device)
    indexed_lengths = torch.full((batch,), 512, dtype=torch.int32, device=device)
    sink = torch.zeros((q_heads,), dtype=torch.float32, device=device)

    def _run_pipeline(pool, *, tag: str, fixed_mla_indices: torch.Tensor | None = None):
        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            latent_cache = pool.pages[latent_name]
            index_cache = pool.pages[index_name]
            swa_cache = pool.window(layer)

            swa_writer = PreparedCompressedCacheWriter(
                swa_values, swa_cache, swa_slots, page_size=PAGE_TOKENS, kind="swa",
                session=session, name=f"swa_write.{tag}",
            )
            latent_writer = PreparedCompressedCacheWriter(
                kv_values, latent_cache, slot_mapping, page_size=page_size, kind="indexed",
                session=session, name=f"latent_write.{tag}",
            )
            idx_out = torch.empty((batch, 512), dtype=torch.int32, device=device)
            indexer = PreparedMXFP4Indexer(
                q_index, q_weights, index_cache, page_table, cache_lengths, active_width, idx_out,
                page_size=page_size, session=session, name=f"indexer.{tag}", workspace=None, mode="decode",
            )
            mla_indices = idx_out if fixed_mla_indices is None else fixed_mla_indices.clone()
            mla_out = torch.empty_like(q_mla)
            mla_op = PreparedCompressedMLA(
                q_mla, swa_cache, swa_indices, swa_lengths, sink, mla_out,
                indexed=latent_cache, indexed_indices=mla_indices, indexed_lengths=indexed_lengths,
                page_table=page_table, window_page_size=PAGE_TOKENS, indexed_page_size=page_size,
                mode="decode", session=session, name=f"mla.{tag}", workspace=None,
            )

            # Verify tuning fixtures preserve interleaved cache strides directly.
            idx_state = require_prepared(indexer.plan, "attention.dsa_indexer", device)
            idx_fix = indexer_fixture.acquire_inputs(idx_state, indexer.arguments, session)
            assert idx_fix.arguments["index_k_cache"].stride() == index_cache.stride()
            mla_fix = mla_fixture.Inputs(
                q_mla, swa_cache, latent_cache, mla_op.inputs, "deepseek_v41", PAGE_TOKENS, page_size,
            )
            assert mla_fix.indexed.stride() == latent_cache.stride()

            # Execute writers + indexer + MLA inside a CUDA graph.
            swa_writer(swa_values)
            latent_writer(kv_values)
            indexer.write_keys(index_keys, slot_mapping)
            indexer()
            mla_op()
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                indexer()
                mla_op()
            idx_out.fill_(-7)
            mla_out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            graph.reset()

            return (
                latent_cache.clone(),
                index_cache.clone(),
                idx_out.clone(),
                mla_out.clone(),
            )

    lat_8p, idx_k_8p, topk_8p, out_8p = _run_pipeline(pool_8p, tag="8plane")
    lat_il, idx_k_il, topk_il, out_il = _run_pipeline(pool_il, tag="interleaved", fixed_mla_indices=topk_8p)

    # 0-ULP bit-exact parity across written pages, top-512 DSA selected scores, and MLA output.
    for page_id in page_order.tolist():
        assert torch.equal(lat_il[page_id], lat_8p[page_id])
        assert torch.equal(idx_k_il[page_id], idx_k_8p[page_id])
    # Indexer top-512 selected scores must match identically at 0-ULP (equal-score cutoff
    # ties may legitimately pick any tied key across parallel CTAs).
    ref_scores = _reference_indexer_scores(q_index, index_keys, q_weights)
    for row in range(batch):
        order = (
            torch.arange(total_kv_rows, device=device)
            if row == 0
            else torch.cat([
                torch.arange(b * page_size, (b + 1) * page_size, device=device)
                for b in range(blocks - 1, -1, -1)
            ])
        )
        logical_scores = ref_scores[row][order]
        valid_8p = topk_8p[row] >= 0
        valid_il = topk_il[row] >= 0
        assert torch.equal(valid_il, valid_8p)
        sel_8p = logical_scores[topk_8p[row][valid_8p].long()].sort().values
        sel_il = logical_scores[topk_il[row][valid_il].long()].sort().values
        assert torch.equal(sel_il, sel_8p)
    assert torch.equal(out_il, out_8p)

    # Sibling planes in the shared interleaved slab are completely untouched.
    for name, before in sentinel_before.items():
        assert torch.equal(pool_il.pages[name], before), f"corrupted sibling plane {name}"
