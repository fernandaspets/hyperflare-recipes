# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed multi-request prefill parameter, catalog, sizing, and decoder boundary contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.dspark import PreparedFeedbackCapture
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.window_indices import PreparedWindowIndices
from hyperflare_recipes.recipes.deepseek41 import bootstrap
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _prefill_dma_tokens
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement, SM103Config


def test_deepseek41_packed_prefill_parameter_and_catalog_filtering():
    default_cfg = PreparationConfig()
    assert default_cfg.packed_prefill is False
    assert default_cfg.packed_prefill_shapes == ()
    assert default_cfg.packed_prefill_max_tokens == 0
    assert default_cfg.packed_prefill_max_batch == 1

    # Verify CLI parameter defaults and status labels reflect opt-in behavior.
    spec = DeepSeek41Parameters.__dataclass_fields__["packed_prefill"].metadata["ignition_param_spec"]
    assert spec.default_label == "off"
    assert spec.status_label(False) is None
    assert spec.status_label(True) == "packed prefill"

    with pytest.raises(TypeError):
        DeepSeek41Parameters(packed_prefill=1)

    c16 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=16, prefill_chunk=4096, packed_prefill=True)
    )
    assert c16.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
    )
    assert all(width <= 128 for _, width, _ in c16.packed_prefill_shapes)
    assert c16.packed_prefill_max_tokens == 2048
    assert c16.packed_prefill_max_batch == 16

    c8_1024 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=8, prefill_chunk=1024, packed_prefill=True)
    )
    assert c8_1024.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
    )

    c2 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=2, prefill_chunk=512, packed_prefill=True)
    )
    assert c2.packed_prefill_shapes == ((2, 128, 256),)

    c1 = PreparationConfig(
        parameters=replace(default_cfg.parameters, max_concurrency=1, prefill_chunk=512, packed_prefill=True)
    )
    assert c1.packed_prefill_shapes == ()

    # Opt-in --wide-packed-prefill adds w > 128 shapes while capping packed capacity at <= 2048.
    with pytest.raises(ValueError, match="--wide-packed-prefill requires --packed-prefill"):
        DeepSeek41Parameters(wide_packed_prefill=True)
    with pytest.raises(TypeError, match="wide_packed_prefill must be a boolean"):
        DeepSeek41Parameters(packed_prefill=True, wide_packed_prefill=1)

    c16_wide = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=16,
            prefill_chunk=4096,
            packed_prefill=True,
            wide_packed_prefill=True,
        )
    )
    assert c16_wide.packed_prefill_shapes == (
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 2048),
        (2, 1024, 2048),
        (4, 512, 2048),
        (8, 256, 2048),
    )
    assert all(packed <= 2048 for _, _, packed in c16_wide.packed_prefill_shapes)
    assert c16_wide.packed_prefill_max_tokens == 2048
    assert c16_wide.packed_prefill_max_batch == 16

    c4_wide_2048 = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            max_concurrency=4,
            prefill_chunk=2048,
            packed_prefill=True,
            wide_packed_prefill=True,
        )
    )
    assert c4_wide_2048.packed_prefill_shapes == (
        (4, 128, 512),
        (2, 1024, 2048),
        (4, 512, 2048),
    )


def test_deepseek41_packed_prefill_sizing_disabled_and_enabled(monkeypatch):
    def fake_create_all_gather(group, device, *, max_rows, columns, ipc=None):
        return SimpleNamespace(kind="pcie_gather", max_rows=max_rows, columns=columns, ipc=ipc)

    monkeypatch.setattr(bootstrap, "create_all_gather_runtime", fake_create_all_gather)
    storage = SimpleNamespace(peer_storage="ipc_handle")
    local_coord = SimpleNamespace(spans_hosts=False)
    base_params = bootstrap._default_parameters()

    # Disabled (default): TP4 context gather uses decode bound (128) and row-sharded 4K DMA uses 2048.
    cfg_off = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(base_params, max_concurrency=32, prefill_chunk=4096, row_shard_prefill=True),
    )
    assert cfg_off.packed_prefill is False
    ctx_off = bootstrap._context_gather_runtime(
        cfg_off, None, "cpu", coordinator=local_coord, core_storage=storage, collective="shared"
    )
    assert ctx_off.max_rows == max(128, cfg_off.decode_tokens)
    assert _prefill_dma_tokens(cfg_off) == 2048

    # Enabled: TP4 context gather covers packed_prefill_max_tokens (2048) and DMA covers 1.2x (2496).
    cfg_on = PreparationConfig(
        devices=(0, 1, 2, 3),
        parameters=replace(
            base_params, max_concurrency=32, prefill_chunk=4096, row_shard_prefill=True, packed_prefill=True
        ),
    )
    ctx_on = bootstrap._context_gather_runtime(
        cfg_on, None, "cpu", coordinator=local_coord, core_storage=storage, collective="shared"
    )
    assert ctx_on.max_rows == 2048
    assert _prefill_dma_tokens(cfg_on) == 2496


def test_deepseek41_packed_prefill_rejects_sm103_and_absent_terminal_op(monkeypatch, tmp_path):
    from ignition.preparation import runtime_core_pb2 as _pb2

    base = bootstrap._default_parameters()
    sm103_cfg = SM103Config(placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),))

    # SM103 reference preparation accepts default packed_prefill=False and rejects explicit packed_prefill=True.
    ref_off = PreparationConfig(
        devices=(0,),
        kernel_cache=str(tmp_path),
        parameters=replace(base, packed_prefill=False),
        sm103=sm103_cfg,
    )
    assert ref_off.packed_prefill_shapes == ()

    with pytest.raises(ValueError, match="reference SM103.*--packed-prefill"):
        PreparationConfig(
            devices=(0,),
            kernel_cache=str(tmp_path),
            parameters=replace(base, packed_prefill=True),
            sm103=sm103_cfg,
        )

    # Absent TERMINAL_PREFILL protobuf operation rejects explicit packed_prefill=True early.
    monkeypatch.delattr(_pb2, "TERMINAL_PREFILL", raising=False)
    off_without_op = PreparationConfig(parameters=replace(base, packed_prefill=False))
    assert off_without_op.packed_prefill_shapes == ()

    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        PreparationConfig(parameters=replace(base, packed_prefill=True))


@pytest.mark.parametrize("batch,width,packed,expected_suffix", [(2, 129, 512, 256), (4, 512, 2048, 512), (8, 256, 2048, 1024)])
def test_deepseek41_packed_prefill_decoder_builds_per_request_suffix_for_lanes_above_128(
    monkeypatch, batch, width, packed, expected_suffix
):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    allocated_scratch = []

    class _StopAfterPacking(Exception):
        pass

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.Scratch,
        "allocate",
        staticmethod(lambda tokens, *args, **kwargs: allocated_scratch.append(tokens) or SimpleNamespace(attention=SimpleNamespace(output=torch.zeros((tokens, 1))))),
    )
    monkeypatch.setattr(
        decoder,
        "PreparedEmbedding",
        lambda *args, **kwargs: (_ for _ in ()).throw(_StopAfterPacking()),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
            draft=None,
        ),
        draft=None,
        layers=tuple(SimpleNamespace(engram=None) for _ in range(40)),
        shard=SimpleNamespace(world_size=4),
        embedding=None,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros(1),
        hidden=torch.zeros((batch, 5120)),
        local_logits=torch.zeros((batch, 1)),
        logits=torch.zeros((batch, 1)),
    )
    meta = Metadata.allocate(packed, batch, 2, "cpu", max_query_tokens=width)
    with pytest.raises(_StopAfterPacking):
        decoder.PreparedDecoder(
            weights, None, scratch, meta, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="packed-wide", workspace=None,
        )
    assert allocated_scratch == [expected_suffix]


def test_split_proposal_storage_aliases_narrow_probabilities_onto_wide():
    from hyperflare_recipes.components.packed_speculation import SplitProposalStorage

    wide = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        128,
        8,
        129280,
        device="cpu",
        existing_storages=(),
    )
    narrow = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        32,
        8,
        32320,
        device="cpu",
        existing_storages=(wide,),
    )
    assert narrow.probabilities.shape == (32, 7, 32320)
    assert narrow.probabilities.dtype == torch.float32
    assert narrow.probabilities.is_contiguous()
    assert narrow.probabilities.data_ptr() == wide.probabilities.data_ptr()
    # Metadata buffers remain independent between wide and narrow catalogs.
    assert narrow.drafts.data_ptr() != wide.drafts.data_ptr()
    assert narrow.candidates.data_ptr() != wide.candidates.data_ptr()

    # Block-scaled BF16 wide storage aliases both narrow FP32 VP probabilities (raw byte view)
    # and narrow BF16 full-vocab probabilities + FP32 block scales.
    wide_bf16 = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        64,
        8,
        129280,
        device="cpu",
        probability_dtype=torch.bfloat16,
        scale_blocks=1010,
        existing_storages=(),
    )
    narrow_vp = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        32,
        8,
        32320,
        device="cpu",
        mass_blocks=127,
        existing_storages=(wide_bf16,),
    )
    assert narrow_vp.probabilities.shape == (32, 7, 32320)
    assert narrow_vp.probabilities.dtype == torch.float32
    assert narrow_vp.probabilities.is_contiguous()
    assert narrow_vp.probabilities.data_ptr() == wide_bf16.probabilities.data_ptr()
    assert narrow_vp.probability_block_scales is None

    narrow_bf16 = bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        16,
        8,
        129280,
        device="cpu",
        probability_dtype=torch.bfloat16,
        scale_blocks=1010,
        existing_storages=(wide_bf16,),
    )
    assert narrow_bf16.probabilities.dtype == torch.bfloat16
    assert narrow_bf16.probabilities.data_ptr() == wide_bf16.probabilities.data_ptr()
    assert narrow_bf16.probability_block_scales is not None
    assert narrow_bf16.probability_block_scales.data_ptr() == wide_bf16.probability_block_scales.data_ptr()
    assert narrow_bf16.drafts.data_ptr() != wide_bf16.drafts.data_ptr()


def test_packed_prefill_swa_window_matches_solo_at_128_and_diverges_above_128():
    """At length <= 128, packed SWA window indices match solo suffix replay; > 128 resets replay_start."""
    device = torch.device("cpu")
    # Packed (B=2, W=128, P=256) with cold start=0 (length 128) and warm start=17 (length 128).
    packed_meta = Metadata.allocate(256, 2, 4, device, max_query_tokens=128)
    packed_meta.starts.copy_(torch.tensor([0, 17], dtype=torch.int64))
    packed_meta.lengths.copy_(torch.tensor([128, 128], dtype=torch.int32))
    packed_meta.query_start_loc.copy_(torch.tensor([0, 128, 256], dtype=torch.int32))
    packed_meta.state_rows.copy_(torch.tensor([1, 2], dtype=torch.int64))
    packed_meta.live_counts.copy_(torch.tensor([256, 2], dtype=torch.int32))
    packed_meta.requests[:128] = 0
    packed_meta.requests[128:] = 1
    packed_meta.positions[:128] = torch.arange(0, 128, dtype=torch.int64)
    packed_meta.positions[128:] = torch.arange(17, 145, dtype=torch.int64)

    packed_win_op = PreparedWindowIndices(packed_meta, mode="prefill", tokens=256, page_size=256, width=128).functional()
    packed_win = packed_win_op(packed_meta)

    solo_meta = Metadata.allocate(256, 1, 4, device, max_query_tokens=256)
    suffix_op = PreparedDecoderSuffix(solo_meta, window=128).functional()
    solo_win_op = PreparedWindowIndices(
        Metadata.allocate(128, 1, 4, device, max_query_tokens=128),
        mode="prefill", tokens=128, page_size=256, width=128,
    ).functional()

    for lane, start in enumerate((0, 17)):
        solo_meta.starts.fill_(start)
        solo_meta.lengths.fill_(128)
        solo_meta.query_start_loc.copy_(torch.tensor([0, 128], dtype=torch.int32))
        solo_meta.state_rows.fill_(lane + 1)
        solo_meta.live_counts.copy_(torch.tensor([128, 1], dtype=torch.int32))
        solo_meta.positions.fill_(-1)
        solo_meta.positions[:128] = torch.arange(start, start + 128, dtype=torch.int64)
        suffix = suffix_op.begin(solo_meta)
        assert suffix.replay_start.item() == 0
        solo_win = solo_win_op(suffix.metadata, replay_start=suffix.replay_start)
        sl = slice(lane * 128, (lane + 1) * 128)
        assert torch.equal(packed_win.window_lengths[sl], solo_win.window_lengths)
        # Packed lane `lane` uses page base `lane * 256`; relative cache slots and indices match exactly.
        expected_slots = solo_win.window_slots + lane * 256
        expected_indices = torch.where(solo_win.window_indices >= 0, solo_win.window_indices + lane * 256, -1)
        assert torch.equal(packed_win.window_slots[sl], expected_slots)
        assert torch.equal(packed_win.window_indices[sl], expected_indices)

    # For lengths 129 and 256, solo suffix replay sets replay_start > 0 (clamping window visibility).
    for length in (129, 256):
        solo_meta.starts.fill_(0)
        solo_meta.lengths.fill_(length)
        solo_meta.query_start_loc.copy_(torch.tensor([0, length], dtype=torch.int32))
        solo_meta.live_counts.copy_(torch.tensor([length, 1], dtype=torch.int32))
        solo_meta.positions.fill_(-1)
        solo_meta.positions[:length] = torch.arange(0, length, dtype=torch.int64)
        suffix = suffix_op.begin(solo_meta)
        assert suffix.replay_start.item() == length - 128
        solo_win = solo_win_op(suffix.metadata, replay_start=suffix.replay_start)
        # First retained suffix position attends only to itself (length 1), not to earlier prompt positions.
        assert solo_win.window_lengths[0].item() == 1


def test_feedback_capture_retains_all_rows_for_packed_prefill():
    device = torch.device("cpu")
    single = PreparedFeedbackCapture(Metadata.allocate(512, 1, 2, device), 5120, compact_prefill=True)
    assert single.compact is True
    assert single.shape == (128, 5120)

    packed = PreparedFeedbackCapture(
        Metadata.allocate(512, 4, 2, device, max_query_tokens=128), 5120, compact_prefill=True
    )
    assert packed.compact is False
    assert packed.shape == (512, 5120)


def test_wide_packed_prefill_included_in_to_dict():
    default_params = DeepSeek41Parameters()
    assert default_params.to_dict()["wide_packed_prefill"] is False
    enabled_params = replace(default_params, packed_prefill=True, wide_packed_prefill=True)
    assert enabled_params.to_dict()["wide_packed_prefill"] is True


@pytest.mark.parametrize("suffix_cap", [128, 256, 512])
def test_decoder_boundary_row_shard_dma_handles_variable_suffix_capacity(suffix_cap):
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoderBoundary

    world_size = 2
    half_tokens = 512
    shard_tokens = half_tokens // world_size  # 256
    boundary = PreparedDecoderBoundary.__new__(PreparedDecoderBoundary)
    boundary.row_shard_dma = True
    boundary.shard_csa1 = False
    boundary.world_size = world_size
    boundary.half_tokens = half_tokens
    boundary.shard_tokens = shard_tokens
    boundary.shard_offset_a_i64 = torch.tensor(0, dtype=torch.int64)
    boundary.shard_offset_b_i64 = torch.tensor(half_tokens, dtype=torch.int64)

    def fake_mhc(res_in, *, pre_mix, pre_out):
        s = res_in.shape[0]
        pre_out.fill_(1.5)
        r = torch.arange(s * 4 * 5120, dtype=torch.bfloat16).view(s, 4, 5120) % 17
        p = torch.full((s, 4), 0.25, dtype=torch.float32)
        c = torch.full((s, 4, 4), 0.125, dtype=torch.float32)
        n = torch.full((s, 5120), 2.0, dtype=torch.bfloat16)
        return r, p, c, n

    boundary.mhc = fake_mhc
    boundary.norm_gather_0 = lambda x: torch.cat((x, x), dim=0)
    boundary.norm_gather_1 = lambda x, dependencies=(): torch.cat((x, x), dim=0)
    boundary.global_kv = SimpleNamespace(ratio=1)
    boundary.global_kv.__call__ = lambda *args, **kwargs: None

    class FakeGlobalKV:
        ratio = 1

        def __call__(self, *args, **kwargs):
            return None

    boundary.global_kv = FakeGlobalKV()
    # Suffix gather returns [world_size * suffix_cap, 25648] by repeating rank-0 local slice.
    boundary.suffix_gather = lambda x, dependencies=(): torch.cat((x, x), dim=0)

    indices_vec = torch.arange(suffix_cap, dtype=torch.int64) % (2 * half_tokens)
    live_vec = torch.ones(suffix_cap, dtype=torch.bool)
    live_vec[-1] = False

    class FakePacking:
        capacity = suffix_cap

        def begin(self, metadata):
            return SimpleNamespace(indices=indices_vec, live=live_vec, metadata=metadata)

    boundary.packing = FakePacking()
    incoming = (
        torch.zeros((shard_tokens, 4, 5120), dtype=torch.bfloat16),
        torch.zeros((shard_tokens, 4, 5120), dtype=torch.bfloat16),
    )
    pre_mix = (
        torch.zeros((shard_tokens, 4), dtype=torch.float32),
        torch.zeros((shard_tokens, 4), dtype=torch.float32),
    )
    indices = SimpleNamespace(compressed=lambda ratio: None, angles=None)
    suffix_out, carry_out, attn_mix_suffix = boundary(incoming, pre_mix, SimpleNamespace(), indices)
    residual_suffix, post_suffix, comb_suffix, norm_out = carry_out
    assert residual_suffix.shape == (suffix_cap, 4, 5120)
    assert norm_out.shape == (suffix_cap, 5120)
    assert post_suffix.shape == (suffix_cap, 4)
    assert comb_suffix.shape == (suffix_cap, 4, 4)
    assert attn_mix_suffix.shape == (suffix_cap, 4)
    assert suffix_out.indices.shape == (suffix_cap,)
    # Inactive trailing row must be cleanly zeroed.
    assert torch.all(norm_out[-1] == 0)
    assert torch.all(attn_mix_suffix[-1] == 0)
