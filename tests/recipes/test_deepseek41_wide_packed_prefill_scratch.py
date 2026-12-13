# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for wide packed-prefill suffix scratch and boundary/auxiliary sharing."""

from dataclasses import dataclass, fields, is_dataclass
import gc
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.config import DFly2Config, ModelConfig
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoderBoundary, Scratch
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool


def _flatten_scratch_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _flatten_scratch_tensors(getattr(value, field.name))


def _unique_storage_bytes(tensors) -> int:
    seen: dict[int, int] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        seen.setdefault(storage._cdata, storage.nbytes())
    return sum(seen.values())


def _overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.nbytes == 0 or right.nbytes == 0:
        return False
    return max(left.data_ptr(), right.data_ptr()) < min(
        left.data_ptr() + left.nbytes, right.data_ptr() + right.nbytes
    )


def _make_stub_decoder_env(monkeypatch, *, draft_config=None, has_draft=False):
    class FakeLayer:
        def __init__(self, index, layer_weights, tables, layer_scratch, layer_metadata, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = False
            self.pipelined_attn = None
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.source = source
            self.target = target
            self.packing = packing

    monkeypatch.setattr(decoder, "PreparedTableRequests", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder, "PreparedEmbedding", lambda *args, **kwargs: SimpleNamespace(functional=lambda **kw: None)
    )
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *args, **kwargs: None)

    model_cfg = ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "decoder_start_layer_id": 20,
        },
        {},
        draft_override=draft_config,
    )

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    pool = ContinuationPool.allocate(model_cfg, 16, 2, "cpu")
    layers = tuple(FakeLayerWeights(engram=None, attention={}) for _ in range(40))
    weights = SimpleNamespace(
        config=model_cfg,
        draft=object() if has_draft else None,
        layers=layers,
        shard=TensorParallelShard(0, 4),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    return weights, pool


def test_scratch_allocate_no_engram_reuses_residual_and_slices_cleanly():
    with_engram = Scratch.allocate(16, 4, 4, "cpu", include_engram=True)
    assert with_engram.engram is not None
    assert not _overlap(with_engram.residual, with_engram.engram_residual)

    no_engram = Scratch.allocate(16, 0, 1, "cpu", local_logits_rows=0, full_logits_rows=0, include_engram=False)
    assert no_engram.engram is None
    assert no_engram.engram_residual is no_engram.residual
    assert no_engram.hidden.shape == (0, 5120)
    assert no_engram.local_logits.numel() == 0
    assert no_engram.logits.numel() == 0
    assert no_engram.logits is no_engram.local_logits

    sliced = no_engram.rows(8, 0)
    assert sliced.engram is None
    assert sliced.engram_residual.shape == (8, 4, 5120)
    assert sliced.engram_residual.data_ptr() == sliced.residual.data_ptr()
    assert sliced.hidden.shape == (0, 5120)


@pytest.mark.parametrize("dp_ep,expected_world,max_shared_mb", [(True, 1, 460.0), (False, 4, 350.0)])
def test_wide_packed_prefill_output_scratch_omits_engram_logits_and_shares_storage(
    monkeypatch, dp_ep, expected_world, max_shared_mb
):
    weights, pool = _make_stub_decoder_env(monkeypatch)
    examples: dict = {}

    # Allocate encoder scratch through the SAME `examples` dict to prove output_scratch
    # uses a dedicated sub-dict and never aliases encoder scratch at PreparedDecoderBoundary.
    prefill_storage = Scratch.allocate(
        2048, 16, expected_world, "cpu", candidate_tokens=128, examples=examples
    )

    shapes = (
        ("w_b8_w256_p2048", 8, 256, 2048, 1024),
        ("w_b4_w512_p2048", 4, 512, 2048, 512),
        ("w_b2_w1024_p2048", 2, 1024, 2048, 256),
        ("solo_2048", 1, 2048, 2048, 128),
        ("solo_256_diff_samples", 1, 256, 256, 128),
    )
    decoders = {}
    for name, batch, req_tokens, packed_tokens, expected_cap in shapes:
        meta = Metadata.allocate(packed_tokens, batch, 10, "cpu", max_query_tokens=req_tokens)
        samples = 16 if name == "solo_256_diff_samples" else batch
        dec = decoder.PreparedDecoder(
            weights,
            None,
            prefill_storage.rows(packed_tokens, samples),
            meta,
            pool,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name=name,
            workspace=None,
            examples=examples,
            encoder_only=False,
            dp_ep=dp_ep,
            ep_runtime=object() if dp_ep else None,
            ep_local_only=False,
        )
        assert dec.dp_ep is dp_ep
        assert dec.packing is not None
        assert dec.packing.capacity == expected_cap
        assert dec.output_scratch.attention.query.shape == (expected_cap, 64 if dp_ep else 16, 512)
        decoders[name] = dec

    largest = decoders["w_b8_w256_p2048"].output_scratch
    assert decoders["solo_256_diff_samples"].output_scratch is decoders["solo_2048"].output_scratch

    full_tensors = tuple(_flatten_scratch_tensors(prefill_storage))
    largest_tensors = tuple(_flatten_scratch_tensors(largest))
    for name, _, _, _, expected_cap in shapes:
        out = decoders[name].output_scratch
        assert out.engram is None
        assert out.engram_residual is out.residual
        assert out.embedding.shape == (expected_cap, 5120)
        assert out.hidden.shape == (0, 5120)
        assert out.local_logits.numel() == 0
        assert out.logits.numel() == 0

        out_tensors = tuple(_flatten_scratch_tensors(out))
        assert len(out_tensors) == len(largest_tensors)
        for cur, top in zip(out_tensors, largest_tensors, strict=True):
            assert cur.is_contiguous()
            if cur.nbytes > 0:
                assert cur.data_ptr() == top.data_ptr()
                assert cur.untyped_storage()._cdata == top.untyped_storage()._cdata
        assert all(not _overlap(cur, enc) for cur in out_tensors for enc in full_tensors)

    all_output_tensors = [
        t for name, _, _, _, _ in shapes for t in _flatten_scratch_tensors(decoders[name].output_scratch)
    ]
    shared_bytes = _unique_storage_bytes(all_output_tensors)
    single_1024_bytes = _unique_storage_bytes(largest_tensors)
    assert shared_bytes == single_1024_bytes
    assert shared_bytes < max_shared_mb * 1e6

    # Unshared path (`examples=None`) still strips dead Engram and logits without aliasing shared examples.
    meta_solo = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)
    solo = decoder.PreparedDecoder(
        weights,
        None,
        prefill_storage.rows(2048, 2),
        meta_solo,
        pool,
        mode="prefill",
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="solo_unshared",
        workspace=None,
        examples=None,
        encoder_only=False,
        dp_ep=dp_ep,
        ep_runtime=object() if dp_ep else None,
        ep_local_only=False,
    )
    assert solo.output_scratch.engram is None
    assert solo.output_scratch.engram_residual is solo.output_scratch.residual
    assert solo.output_scratch.hidden.shape == (0, 5120)
    assert solo.output_scratch.local_logits.numel() == 0
    assert solo.output_scratch.logits.numel() == 0
    assert solo.output_scratch.embedding.untyped_storage()._cdata != largest.embedding.untyped_storage()._cdata

    del decoders, solo, prefill_storage, examples
    gc.collect()


def test_wide_and_narrow_output_scratch_do_not_collide_in_shared_examples(monkeypatch):
    weights, pool = _make_stub_decoder_env(monkeypatch)
    examples: dict = {}
    meta = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)

    wide_storage = Scratch.allocate(2048, 2, 1, "cpu", candidate_tokens=128)
    narrow_storage = Scratch.allocate(2048, 2, 4, "cpu", candidate_tokens=128)

    wide_dec = decoder.PreparedDecoder(
        weights, None, wide_storage, meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="wide_256", workspace=None, examples=examples, dp_ep=True, ep_runtime=object(),
    )
    narrow_dec = decoder.PreparedDecoder(
        weights, None, narrow_storage, meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="narrow_256", workspace=None, examples=examples, dp_ep=False,
    )
    assert wide_dec.dp_ep is True and narrow_dec.dp_ep is False
    assert wide_dec.output_scratch is not narrow_dec.output_scratch
    assert wide_dec.output_scratch.attention.query.shape == (256, 64, 512)
    assert narrow_dec.output_scratch.attention.query.shape == (256, 16, 512)
    assert (
        wide_dec.output_scratch.embedding.untyped_storage()._cdata
        != narrow_dec.output_scratch.embedding.untyped_storage()._cdata
    )


def test_decoder_boundary_row_shard_dma_shares_suffix_gather_buffers_across_capacities(monkeypatch):
    gathered_buffers: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    class FakeComponent:
        plan = None

        def functional(self, *args, **kwargs):
            return self

    class FakeChunkedGather:
        def __init__(self, source, output, **kwargs):
            gathered_buffers.append((source.shape[0], source, output))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(decoder, "PreparedMHC", lambda *args, **kwargs: FakeComponent())
    monkeypatch.setattr(
        decoder,
        "PreparedGlobalKV",
        lambda *args, **kwargs: SimpleNamespace(
            ratio=1,
            compressor=SimpleNamespace(project_values=SimpleNamespace(plan=None)),
            plans=lambda: (),
        ),
    )
    monkeypatch.setattr(decoder, "PreparedGatherShards", lambda *args, **kwargs: FakeComponent())
    monkeypatch.setattr(decoder, "PreparedChunkedGatherShards", FakeChunkedGather)

    model_cfg = ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "decoder_start_layer_id": 20,
        },
        {},
    )
    pool = ContinuationPool.allocate(model_cfg, 8, 2, "cpu")
    source = Scratch.allocate(1024, 1, 4, "cpu", candidate_tokens=128)
    layer_weights = SimpleNamespace(
        attention={"compressor": {}},
        residual={
            "hc_attn_fn": torch.ones((5120, 4), dtype=torch.bfloat16),
            "hc_attn_scale": torch.ones(4, dtype=torch.float32),
            "hc_attn_base": torch.ones((4, 4), dtype=torch.float32),
            "attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16),
        },
    )
    source_indices = SimpleNamespace(metadata=Metadata.allocate(1024, 1, 2, "cpu", max_query_tokens=1024))
    shard = TensorParallelShard(0, 4)

    examples: dict = {}
    for cap in (1024, 512, 256, 128):
        PreparedDecoderBoundary(
            20,
            layer_weights,
            source,
            None,
            SimpleNamespace(capacity=cap),
            pool,
            rotary=None,
            carry=False,
            session=None,
            name=f"b_{cap}",
            workspace=None,
            window_metadata=None,
            source_indices=source_indices,
            row_shard_dma=True,
            shard=shard,
            examples=examples,
        )

    assert [cap for cap, _, _ in gathered_buffers] == [1024, 512, 256, 128]
    top_in, top_out = gathered_buffers[0][1], gathered_buffers[0][2]
    assert top_in.shape == (1024, 25648)
    assert top_out.shape == (4096, 25648)
    assert not _overlap(top_in, top_out)
    for cap, buf_in, buf_out in gathered_buffers:
        assert buf_in.shape == (cap, 25648) and buf_in.is_contiguous()
        assert buf_out.shape == (4 * cap, 25648) and buf_out.is_contiguous()
        assert buf_in.data_ptr() == top_in.data_ptr()
        assert buf_in.untyped_storage()._cdata == top_in.untyped_storage()._cdata
        assert buf_out.data_ptr() == top_out.data_ptr()
        assert buf_out.untyped_storage()._cdata == top_out.untyped_storage()._cdata

    # `examples=None` keeps fresh unshared buffers.
    gathered_buffers.clear()
    for cap in (256, 128):
        PreparedDecoderBoundary(
            20,
            layer_weights,
            source,
            None,
            SimpleNamespace(capacity=cap),
            pool,
            rotary=None,
            carry=False,
            session=None,
            name=f"solo_{cap}",
            workspace=None,
            window_metadata=None,
            source_indices=source_indices,
            row_shard_dma=True,
            shard=shard,
            examples=None,
        )
    assert gathered_buffers[0][1].untyped_storage()._cdata != gathered_buffers[1][1].untyped_storage()._cdata
    assert gathered_buffers[0][2].untyped_storage()._cdata != gathered_buffers[1][2].untyped_storage()._cdata

    gathered_buffers.clear()
    del examples, source
    gc.collect()


def test_decoder_auxiliary_shares_declaration_tensor_for_dspark_and_dfly2(monkeypatch):
    dspark_draft_cfg = SimpleNamespace(target_layers=(24, 28, 32, 36))
    weights, pool = _make_stub_decoder_env(monkeypatch, draft_config=dspark_draft_cfg, has_draft=True)
    examples: dict = {}
    storage = Scratch.allocate(2048, 8, 4, "cpu", candidate_tokens=128)

    dspark_aux = []
    for batch, req_tokens in ((8, 256), (4, 512), (2, 1024), (1, 2048)):
        meta = Metadata.allocate(2048, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights, None, storage.rows(2048, batch), meta, pool, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"dspark_{batch}", workspace=None, examples=examples,
        )
        dspark_aux.append((dec.packing.capacity, dec.auxiliary, dec.output_scratch))

    top_aux = dspark_aux[0][1]
    assert top_aux.shape == (1024, 4 * 5120) and top_aux.dtype == torch.bfloat16
    for cap, aux, out_scratch in dspark_aux:
        assert aux.shape == (cap, 4 * 5120) and aux.is_contiguous()
        assert aux.data_ptr() == top_aux.data_ptr()
        assert aux.untyped_storage()._cdata == top_aux.untyped_storage()._cdata
        assert all(not _overlap(aux, t) for t in _flatten_scratch_tensors(out_scratch))
        assert all(not _overlap(aux, t) for t in _flatten_scratch_tensors(storage))

    # Encoder-only keeps auxiliary=None.
    enc_meta = Metadata.allocate(256, 1, 4, "cpu", max_query_tokens=256)
    enc_dec = decoder.PreparedDecoder(
        weights, None, storage.rows(256, 1), enc_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="enc_only", workspace=None, examples=examples, encoder_only=True,
    )
    assert enc_dec.auxiliary is None

    # Empty auxiliary (draft=None) does not replace or retain non-empty shared auxiliary storage.
    weights_no_draft = SimpleNamespace(**{**weights.__dict__, "draft": None})
    no_draft_dec = decoder.PreparedDecoder(
        weights_no_draft, None, storage.rows(256, 1), enc_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="no_draft", workspace=None, examples=examples,
    )
    assert no_draft_dec.auxiliary.shape == (128, 0)
    assert no_draft_dec.auxiliary.untyped_storage().nbytes() == 0

    # Unshared path (`examples=None`) allocates an independent auxiliary tensor.
    solo_meta = Metadata.allocate(2048, 2, 10, "cpu", max_query_tokens=1024)
    solo_dec = decoder.PreparedDecoder(
        weights, None, storage.rows(2048, 2), solo_meta, pool, mode="prefill",
        runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
        name="dspark_solo", workspace=None, examples=None,
    )
    assert solo_dec.auxiliary.shape == (256, 4 * 5120)
    assert solo_dec.auxiliary.untyped_storage()._cdata != top_aux.untyped_storage()._cdata

    # DFly2 int32 auxiliary shares independently by dtype under the same examples dict.
    dfly2_cfg = DFly2Config(
        layers=4,
        block_size=16,
        noise_token=0,
        target_kv_layers=(20,),
        target_index_layers=(24, 28, 32, 36),
        index_topk=256,
        experts=64,
        top_k=4,
        correction_intermediate=1024,
        mtp_fusion="residual",
        max_block_slots=8,
    )
    weights_dfly2, pool_dfly2 = _make_stub_decoder_env(monkeypatch, draft_config=dfly2_cfg, has_draft=True)
    dfly2_examples: dict = {}
    dfly2_aux = []
    for batch, req_tokens in ((4, 512), (2, 1024), (1, 2048)):
        meta = Metadata.allocate(2048, batch, 10, "cpu", max_query_tokens=req_tokens)
        dec = decoder.PreparedDecoder(
            weights_dfly2, None, storage.rows(2048, batch), meta, pool_dfly2, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None, session=None,
            name=f"dfly2_{batch}", workspace=None, examples=dfly2_examples,
        )
        dfly2_aux.append((dec.packing.capacity, dec.auxiliary))

    top_dfly2 = dfly2_aux[0][1]
    assert top_dfly2.shape == (512, 4, 256) and top_dfly2.dtype == torch.int32
    for cap, aux in dfly2_aux:
        assert aux.shape == (cap, 4, 256) and aux.is_contiguous()
        assert aux.data_ptr() == top_dfly2.data_ptr()
        assert aux.untyped_storage()._cdata == top_dfly2.untyped_storage()._cdata

    del dspark_aux, dfly2_aux, storage, examples, dfly2_examples
    gc.collect()
