# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for snapshotting async auxiliary-stream tensor inputs."""

from types import SimpleNamespace

import torch

import hyperflare_recipes.components.collectives as collectives_mod
import hyperflare_recipes.components.dspark as dspark_mod


class _FakeFlareOps:
    def __init__(self):
        self.calls: list[torch.Tensor] = []

    def snapshot(self, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()
        self.calls.append(tensor)
        return out


def _make_ep_all_to_all(stream_handle: int):
    ep = collectives_mod.PreparedEpAllToAll.__new__(collectives_mod.PreparedEpAllToAll)
    ep._default_live = torch.tensor([4], dtype=torch.int32)
    ep._token = torch.zeros((1,), dtype=torch.int64)
    ep.handle = 7
    ep.stream_handle = stream_handle
    ep.handoff_ev = SimpleNamespace(handle=11)
    ep.done_ev = SimpleNamespace(handle=13)
    ep.ep_scales = None
    ep._dummy_scale = torch.zeros((1,), dtype=torch.uint8)
    ep.ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
    ep.ep_values = torch.zeros((4, 8), dtype=torch.bfloat16)
    ep.ep_topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    ep.ep_topk_weights = torch.zeros((4, 2), dtype=torch.float32)
    ep.dispatch_codec = "bf16"
    return ep


def test_materialize_async_input_passthrough_without_flare_op(monkeypatch):
    monkeypatch.setattr(collectives_mod.torch, "ops", SimpleNamespace())
    tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
    assert collectives_mod._materialize_async_input(tensor) is tensor


def test_ep_dispatch_snapshots_explicit_live_local_on_async_stream(monkeypatch):
    fake_flare = _FakeFlareOps()
    monkeypatch.setattr(collectives_mod.torch, "ops", SimpleNamespace(flare=fake_flare))
    started = []
    waited = []
    barriers = []

    def _fake_start(source, topk_ids, topk_weights, live, token, deps, handle, stream, handoff, done):
        started.append(live)

    def _fake_wait(live, token, deps, values, scales, ids, weights, valid, handle, done):
        waited.append(live)

    monkeypatch.setattr(collectives_mod, "_ep_dispatch_start", _fake_start)
    monkeypatch.setattr(collectives_mod, "_ep_dispatch_wait", _fake_wait)
    monkeypatch.setattr(collectives_mod, "order_barrier", lambda src, toks: barriers.append((src, toks)))

    ep = _make_ep_all_to_all(stream_handle=2)
    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    topk_weights = torch.zeros((4, 2), dtype=torch.float32)

    live_slice = torch.tensor([3, 1], dtype=torch.int32)[:1]
    pending = ep.start_dispatch(src, topk_ids, topk_weights, live_local=live_slice)
    ep.finish_dispatch(pending)

    assert len(fake_flare.calls) == 1
    assert fake_flare.calls[0] is live_slice
    assert started[0] is not live_slice
    assert started[0] is pending[3]
    assert waited[0] is started[0]
    assert torch.equal(started[0], live_slice)
    assert len(barriers) == 1

    live_derived = (torch.tensor([5], dtype=torch.int64) - 2).clamp(0, 4).to(torch.int32)
    pending_derived = ep.start_dispatch(src, topk_ids, topk_weights, live_local=live_derived)
    ep.finish_dispatch(pending_derived)

    assert len(fake_flare.calls) == 2
    assert fake_flare.calls[1] is live_derived
    assert started[1] is not live_derived
    assert waited[1] is started[1]
    assert torch.equal(started[1], live_derived)


def test_ep_dispatch_skips_snapshot_for_default_live_or_inline_stream(monkeypatch):
    fake_flare = _FakeFlareOps()
    monkeypatch.setattr(collectives_mod.torch, "ops", SimpleNamespace(flare=fake_flare))
    started = []
    monkeypatch.setattr(collectives_mod, "_ep_dispatch_start", lambda *args: started.append(args[3]))
    monkeypatch.setattr(collectives_mod, "order_barrier", lambda *args: None)

    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    topk_weights = torch.zeros((4, 2), dtype=torch.float32)

    async_ep = _make_ep_all_to_all(stream_handle=2)
    async_ep.start_dispatch(src, topk_ids, topk_weights, live_local=None)
    assert started[0] is async_ep._default_live

    inline_ep = _make_ep_all_to_all(stream_handle=-1)
    live_slice = torch.tensor([2, 0], dtype=torch.int32)[:1]
    inline_ep.start_dispatch(src, topk_ids, topk_weights, live_local=live_slice)
    assert started[1] is live_slice
    assert fake_flare.calls == []


def test_dspark_start_prepare_snapshots_positions_across_start_and_join(monkeypatch):
    fake_flare = _FakeFlareOps()
    monkeypatch.setattr(collectives_mod.torch, "ops", SimpleNamespace(flare=fake_flare))
    started_positions = []
    joined_positions = []

    monkeypatch.setattr(dspark_mod, "_start_dspark_context", lambda *args: started_positions.append(args[1]))
    monkeypatch.setattr(dspark_mod, "_join_dspark_context", lambda *args: joined_positions.append(args[2]))

    ctx = dspark_mod.PreparedContext.__new__(dspark_mod.PreparedContext)
    ctx._overlap_supported = True
    ctx._overlap_buffer_layouts = [((2, 4), torch.bfloat16)]
    ctx._overlap_workspace_nbytes = 16
    ctx.stages = []
    ctx._gather_parts = [SimpleNamespace(single=True, handle=0)]
    ctx._gather_starts = [0]
    ctx._gather_ends = [4]
    ctx._main_weights = (torch.empty(1), torch.empty(1))
    ctx._main_gain = torch.empty(1)
    ctx._main_act_scale = torch.empty(1)
    ctx._main_scale_kind = 0
    ctx._kv_weights = (torch.empty(1), torch.empty(1))
    ctx._kv_gain = torch.empty(1)
    ctx._kv_act_scale = torch.empty(1)
    ctx._kv_scale_kind = 0
    ctx.plans = (0, 1, 2)
    ctx.norm = SimpleNamespace(weight=torch.empty(1), eps=1e-6, zero_centered=False)
    ctx.kv_norm_weights = torch.empty(1)
    ctx.rotary = SimpleNamespace(frequencies={False: torch.empty(1)})
    ctx.eps = 1e-6
    ctx.stream_handle = 3

    auxiliary = torch.zeros((4, 8), dtype=torch.bfloat16)
    positions_slice = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)[:4]
    metadata = SimpleNamespace(
        positions=positions_slice,
        starts=torch.zeros((1,), dtype=torch.int64),
        requests=torch.zeros((4,), dtype=torch.int64),
        state_rows=torch.zeros((1,), dtype=torch.int64),
    )

    state = ctx.start_prepare(auxiliary, metadata)
    ctx.commit_prepared(state, torch.tensor([4], dtype=torch.int64), metadata)

    assert len(fake_flare.calls) == 1
    assert fake_flare.calls[0] is positions_slice
    assert started_positions[0] is not positions_slice
    assert started_positions[0] is state[1]
    assert joined_positions[0] is started_positions[0]
    assert torch.equal(started_positions[0], positions_slice)


def test_materialize_async_input_emits_flare_snapshot_in_fx():
    import importlib

    from torch.fx.experimental.proxy_tensor import make_fx

    importlib.import_module("ignition.preparation.compilation")
    x = torch.tensor([1, 2, 3], dtype=torch.int32)

    def _fn(a):
        expr = (a.cumsum(0)[-1:] - 1).clamp(0, 7).to(torch.int32)
        return collectives_mod._materialize_async_input(expr)

    gm = make_fx(_fn)(x)
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert torch.ops.flare.snapshot.default in targets

