# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import moe
from hyperflare_recipes.fixtures.fused_moe import ExpertBenchmarkInputs


@dataclass
class _FakeRouterScratch:
    ids: torch.Tensor
    weights: torch.Tensor
    selected_logits: torch.Tensor


def _fake_allocate_router(tokens, device, *, experts, top_k):
    return _FakeRouterScratch(
        ids=torch.empty((tokens, top_k), dtype=torch.int32, device=device),
        weights=torch.empty((tokens, top_k), dtype=torch.float32, device=device),
        selected_logits=torch.empty((tokens, top_k), dtype=torch.float32, device=device),
    )


def test_expert_benchmark_inputs_pads_tail_routes_and_weights(monkeypatch):
    import b12x.moe.fused_moe.workloads as workloads

    seen_tokens = []

    def fake_make_tuning_routes(tokens, top_k, experts, *, device):
        seen_tokens.append(tokens)
        base = torch.arange(tokens * top_k, dtype=torch.int32, device=device).view(tokens, top_k) % experts
        return torch.stack((base, (base + 1) % experts), dim=0)

    monkeypatch.setattr(workloads, "make_tuning_routes", fake_make_tuning_routes)

    source = torch.zeros((64, 16), dtype=torch.bfloat16)
    inputs = ExpertBenchmarkInputs(
        source,
        experts=8,
        top_k=2,
        allocate_router=_fake_allocate_router,
        benchmark_live_tokens=12,
    )
    assert seen_tokens == [12]
    assert inputs.benchmark_live_tokens == 12
    assert isinstance(inputs.routes, torch.Tensor)
    assert inputs.routes.shape == (2, 64, 2)
    assert torch.all(inputs.routes[:, :12] >= 0)
    assert torch.all(inputs.routes[:, 12:] == -1)
    assert inputs.route_weights.shape == (64, 2)
    assert torch.all(inputs.route_weights[:12] > 0)
    assert torch.all(inputs.route_weights[12:] == 0)
    assert inputs.nbytes > 0

    inputs.producers[0]()
    assert torch.all(inputs.router.ids[:12] >= 0)
    assert torch.all(inputs.router.ids[12:] == -1)
    assert torch.all(inputs.router.weights[:12] > 0)
    assert torch.all(inputs.router.weights[12:] == 0)


def test_expert_benchmark_inputs_clamps_full_or_oversized_live_tokens_and_validates(monkeypatch):
    import b12x.moe.fused_moe.workloads as workloads

    seen_tokens = []

    def fake_make_tuning_routes(tokens, top_k, experts, *, device):
        seen_tokens.append(tokens)
        return torch.zeros((1, tokens, top_k), dtype=torch.int32, device=device)

    monkeypatch.setattr(workloads, "make_tuning_routes", fake_make_tuning_routes)

    source = torch.zeros((32, 16), dtype=torch.bfloat16)
    for value in (None, 32, 64):
        inputs = ExpertBenchmarkInputs(
            source,
            experts=8,
            top_k=2,
            allocate_router=_fake_allocate_router,
            benchmark_live_tokens=value,
        )
        assert inputs.benchmark_live_tokens is None
    assert seen_tokens == [32, 32, 32]

    for bad in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="benchmark_live_tokens must be a positive integer"):
            ExpertBenchmarkInputs(
                source,
                experts=8,
                top_k=2,
                allocate_router=_fake_allocate_router,
                benchmark_live_tokens=bad,
            )


def test_strip_unsupported_ep_local_kwargs_handles_benchmark_live_tokens():
    cleaned = moe._strip_unsupported_ep_local_kwargs(
        {"a": 1, "ep_local_world_size": 1, "ep_expert_layout": "interleaved", "benchmark_live_tokens": None},
        "TestBackend",
    )
    assert cleaned == {"a": 1}
    with pytest.raises(ValueError, match="TestBackend does not support benchmark_live_tokens=16"):
        moe._strip_unsupported_ep_local_kwargs({"benchmark_live_tokens": 16}, "TestBackend")


def test_prepared_routed_experts_sets_tuning_live_tokens_invocation_key(monkeypatch):
    from b12x.moe import fused_moe

    captured = {}

    class _FakePlan:
        def request(self, **kwargs):
            captured.setdefault("requests", []).append(kwargs)
            return SimpleNamespace(name=kwargs["name"])

        def scratch_specs(self):
            return ()

    monkeypatch.setattr(fused_moe, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(
        fused_moe,
        "plan_execution",
        lambda **kwargs: captured.update(invocation=dict(kwargs["invocation"])) or _FakePlan(),
    )
    monkeypatch.setattr(moe, "declare", lambda session, reqs: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, fn, **kwargs: None)

    experts = SimpleNamespace(
        num_experts=8,
        hidden_size=64,
        has_csf_blocks=False,
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        representation=None,
        nvfp4_csf=None,
        mxfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token")),
    )
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)
    source = torch.zeros((128, 64), dtype=torch.bfloat16)
    ids = torch.zeros((128, 2), dtype=torch.int32)
    weights = torch.zeros((128, 2), dtype=torch.float32)
    output = torch.zeros((128, 64), dtype=torch.bfloat16)

    moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=object(), name="layer0.experts", benchmark_live_tokens=32,
    )
    assert captured["invocation"]["tuning_live_tokens"] == 32
    assert captured["requests"][0]["benchmark_call"].keywords["benchmark_live_tokens"] == 32

    captured.clear()
    moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=object(), name="layer0.experts", benchmark_live_tokens=128,
    )
    assert "tuning_live_tokens" not in captured["invocation"]
    assert captured["requests"][0]["benchmark_call"].keywords["benchmark_live_tokens"] is None
