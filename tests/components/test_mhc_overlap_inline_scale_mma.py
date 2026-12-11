# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import mhc_overlap
from hyperflare_recipes.components.mhc import MHCWeights


def _make_split_mhc(monkeypatch, *, tokens: int, hidden: int, emit_mxfp8: bool, emit_mxfp8_mma: bool):
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *args, **kwargs: True)
    monkeypatch.setattr(b12x_mhc, "split_lagged_partials_shape", lambda t, h: (t, 4))
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda *args, **kwargs: None)
    finalizers = []
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, fn: finalizers.append(fn))

    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    weights = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )
    class _FakeArena(mhc_overlap.ScratchArena):
        overlap = True
        auxiliary_stream = SimpleNamespace(cuda_stream=0)

    workspace = _FakeArena.__new__(_FakeArena)
    op = mhc_overlap.SplitLaggedMHC(
        (residual,),
        weights,
        session=object(),
        workspace=workspace,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=4,
        norm_eps=1e-6,
        emit_mxfp8=emit_mxfp8,
        emit_mxfp8_mma=emit_mxfp8_mma,
    )
    return op, finalizers, residual


def test_compile_supports_emit_mxfp8_mma_probe():
    def with_flag(ordinal, hidden, pre_only, eps, dtype, *, cluster_size=None, emit_mxfp8=False, emit_mxfp8_mma=False):
        return None

    def without_flag(ordinal, hidden, pre_only, eps, dtype, *, cluster_size=None, emit_mxfp8=False):
        return None

    assert mhc_overlap._compile_supports_emit_mxfp8_mma(with_flag)
    assert not mhc_overlap._compile_supports_emit_mxfp8_mma(without_flag)


def test_split_lagged_mhc_hidden_alignment_gates_emit_mxfp8_mma(monkeypatch):
    op_aligned, _, _ = _make_split_mhc(monkeypatch, tokens=32, hidden=256, emit_mxfp8=False, emit_mxfp8_mma=True)
    assert op_aligned.emit_mxfp8 is True
    assert op_aligned.emit_mxfp8_mma is True

    op_unaligned, _, _ = _make_split_mhc(monkeypatch, tokens=32, hidden=192, emit_mxfp8=False, emit_mxfp8_mma=True)
    assert op_unaligned.emit_mxfp8 is False
    assert op_unaligned.emit_mxfp8_mma is False

    op_unaligned_row, _, _ = _make_split_mhc(monkeypatch, tokens=32, hidden=192, emit_mxfp8=True, emit_mxfp8_mma=True)
    assert op_unaligned_row.emit_mxfp8 is True
    assert op_unaligned_row.emit_mxfp8_mma is False


@pytest.mark.parametrize("backend_supports_mma", [True, False])
def test_split_lagged_mhc_finalize_and_post_y_norm_mma_dispatch(monkeypatch, backend_supports_mma):
    import b12x.norm.mhc as b12x_mhc
    import b12x.preparation as b12x_prep

    op, finalizers, residual = _make_split_mhc(
        monkeypatch, tokens=130, hidden=256, emit_mxfp8=True, emit_mxfp8_mma=True
    )
    compile_calls = []

    if backend_supports_mma:
        def fake_compile(ordinal, hidden, pre_only, eps, dtype, *, cluster_size=None, emit_mxfp8=False, emit_mxfp8_mma=False):
            compile_calls.append((emit_mxfp8, emit_mxfp8_mma))
            return ("post_y_runner", emit_mxfp8_mma)
    else:
        def fake_compile(ordinal, hidden, pre_only, eps, dtype, *, cluster_size=None, emit_mxfp8=False):
            compile_calls.append((emit_mxfp8, None))
            return ("post_y_runner", False)

    monkeypatch.setattr(b12x_mhc, "compile_cluster_post_y_norm", fake_compile)
    monkeypatch.setattr(b12x_prep, "load_programs", lambda runner: None)
    monkeypatch.setattr(mhc_overlap, "_compile_fn_sinkhorn", lambda *args, **kwargs: ("fn_sink", 128))
    monkeypatch.setattr(mhc_overlap, "_SPLIT_MHC_RUNNERS", {})

    finalizers[0]()
    assert op._native_mxfp8_mma is backend_supports_mma
    assert compile_calls == [(True, True if backend_supports_mma else None)]

    seen = []

    def fake_mma_op(*args):
        a_scale_mma = args[10]
        seen.append(("mma", tuple(a_scale_mma.shape), a_scale_mma.dtype))
        a_scale_mma.fill_(127)

    def fake_mxfp8_op(*args):
        a_scales = args[9]
        seen.append(("mxfp8", tuple(a_scales.shape), a_scales.dtype))
        a_scales.fill_(125)

    monkeypatch.setattr(mhc_overlap, "_mhc_cluster_post_y_norm_mxfp8_mma", fake_mma_op)
    monkeypatch.setattr(mhc_overlap, "_mhc_cluster_post_y_norm_mxfp8", fake_mxfp8_op)
    packed_calls = []

    def fake_pack(a_scales, hidden):
        packed_calls.append((tuple(a_scales.shape), hidden))
        return torch.full((1, 2, hidden // 128, 32, 4, 4), 125, dtype=torch.uint8)

    monkeypatch.setattr(mhc_overlap, "pack_mxfp8_scale_mma", fake_pack)

    pre_mix = torch.zeros((130, 4), dtype=torch.float32)
    out, y, a_vals, a_scales, a_scale_mma = op.post_y_norm(residual, pre_mix=pre_mix, return_mma=True)
    assert out.shape == (130, 4, 256)
    assert y.shape == (130, 256)
    assert a_vals.shape == (130, 256)
    assert a_scales.shape == (130, 8)
    assert a_scale_mma.shape == (1, 2, 2, 32, 4, 4)
    assert a_scale_mma.dtype == torch.uint8
    if backend_supports_mma:
        assert seen == [("mma", (1, 2, 2, 32, 4, 4), torch.uint8)]
        assert packed_calls == []
    else:
        assert seen == [("mxfp8", (130, 8), torch.uint8)]
        assert packed_calls == [((130, 8), 256)]


def test_split_lagged_mhc_post_y_norm_return_mma_without_mxfp8(monkeypatch):
    op, _, residual = _make_split_mhc(monkeypatch, tokens=16, hidden=256, emit_mxfp8=False, emit_mxfp8_mma=False)
    monkeypatch.setattr(mhc_overlap, "_mhc_cluster_post_y_norm", lambda *args: None)
    pre_mix = torch.zeros((16, 4), dtype=torch.float32)
    out, y, a_vals, a_scales, a_scale_mma = op.post_y_norm(residual, pre_mix=pre_mix, return_mma=True)
    assert out.shape == (16, 4, 256)
    assert y.shape == (16, 256)
    assert (a_vals, a_scales, a_scale_mma) == (None, None, None)


def test_prepared_layer_fused_mhc_ar_omits_emit_mxfp8_mma(monkeypatch):
    import inspect
    import b12x.norm.mhc as b12x_mhc
    from hyperflare_recipes.recipes.deepseek41 import decoder

    rows = 32
    hidden = 5120
    monkeypatch.setattr(
        b12x_mhc,
        "supports_split_lagged",
        lambda device, max_tokens, h, dtype: 1 <= int(max_tokens) <= 128,
    )
    monkeypatch.setattr(decoder, "_split_mhc_qkv_encoded", lambda *a, **kw: object())

    split_calls = []
    fused_calls = []
    real_fused_sig = inspect.signature(decoder.PreparedFusedMhcAllReducePostYNorm.__init__)

    class _Component:
        plan = object()

        def __init__(self, runtime=None):
            self.runtime = runtime

        def functional(self, **kwargs):
            return self

    def fake_split(*args, **kwargs):
        split_calls.append(kwargs)
        return _Component()

    def fake_fused(*args, **kwargs):
        real_fused_sig.bind(object(), *args, **kwargs)
        fused_calls.append(kwargs)
        return _Component(runtime=kwargs.get("runtime"))

    class _FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMLP",
        "PreparedMHCPost",
        "ConcurrentSharedExpert",
        "PreparedAllReduce",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: _Component(runtime=kw.get("runtime")))
    monkeypatch.setattr(decoder, "SplitLaggedMHC", fake_split)
    monkeypatch.setattr(decoder, "PreparedFusedMhcAllReducePostYNorm", type(
        "_CheckedFusedMhc",
        (),
        {
            "fits": staticmethod(lambda runtime, tokens, h, dtype, device=None: True),
            "__new__": staticmethod(lambda cls, *a, **kw: fake_fused(*a, **kw)),
        },
    ))
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual_weights = {
        "hc_attn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device="meta"),
        "hc_attn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_attn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "attn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device="meta"),
        "hc_ffn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device="meta"),
        "hc_ffn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_ffn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "ffn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None, router=None, correction=None, experts=None, shared=None
        ),
    )
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    layer = decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        SimpleNamespace(token_ids=torch.empty(rows, device="meta")),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4),
        mode="decode",
        runtime=SimpleNamespace(world_size=4, rank=0),
        coordinator=None,
        session=object(),
        name="layer3",
        workspace=_FakeArena(),
        carry=True,
        defer_post=True,
    )
    assert layer.split_mhc is True
    assert layer.attn_fused_mhc is not None
    assert split_calls[0]["emit_mxfp8"] is True
    assert split_calls[0]["emit_mxfp8_mma"] is True
    assert fused_calls[0]["emit_mxfp8"] is True
    assert "emit_mxfp8_mma" not in fused_calls[0]
