# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 registers packed rounds while retaining target-only DSpark continuations."""

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _packed_proposal_depth,
    _prepare_speculation_catalog,
)


@pytest.fixture
def register_catalog(monkeypatch):
    from hyperflare_recipes.components import packed_speculation, parallel_draft

    constructed = []

    class DraftRound:
        def __init__(self, owner, batch, width, name, **options):
            self.owner, self.batch, self.width, self.name = owner, batch, width, name
            self.options, self.prepared = options, False
            self.draft = SimpleNamespace(tag=(batch, width, name)) if options.get("proposal_only") else None
            self.vocabulary_parallel = bool(getattr(owner, "vocabulary_parallel_sampling", True))
            self.block_scaled_probabilities = bool(
                getattr(owner, "block_scaled_probabilities", False)
                and not self.vocabulary_parallel
                and width > 1
            )
            vocab_shard = 32320 if self.vocabulary_parallel else 129280
            self.probability_shape = (batch, max(width - 1, 1), vocab_shard)
            self.probability_dtype = torch.bfloat16 if self.block_scaled_probabilities else torch.float32
            self.probability_scale_shape = (
                (batch, max(width - 1, 1), (vocab_shard + 127) // 128)
                if self.block_scaled_probabilities
                else None
            )
            self.draft_mass_shape = (batch, max(width - 1, 1), 127)
            self.validator = None
            constructed.append(self)

        def prepare(self):
            self.prepared = True

    class Packed:
        def __init__(self, source, target, prefix_limits, confidence_output, **options):
            self.source, self.target = source, target
            self.prefix_limits = prefix_limits
            assert source.prepared and target.prepared
            assert source.batch == target.batch
            assert confidence_output.shape[0] == 2

    class SplitProposal:
        def __init__(self, source, prefix_limits, confidence_output, storage, **options):
            self.source = source
            self.prefix_limits = prefix_limits
            self.storage = storage
            self.grammar_drafts = options.get("packed_grammar_drafts")
            assert source.prepared
            assert confidence_output.shape[0] == 2

    class SplitVerify:
        def __init__(self, target, prefix_limits, storage, *, proposal_width, **options):
            self.target = target
            self.prefix_limits = prefix_limits
            self.storage = storage
            self.proposal_width = proposal_width
            assert target.prepared

    class SplitStorage:
        @classmethod
        def allocate(cls, max_batch, max_width, vocab_shard, *, device,
                     mass_blocks=None, has_rotary_offsets=False,
                     probability_dtype=torch.float32, scale_blocks=None):
            return SimpleNamespace(
                max_batch=max_batch,
                max_width=max_width,
                vocab_shard=vocab_shard,
                mass_blocks=mass_blocks,
                has_rotary_offsets=has_rotary_offsets,
                probability_dtype=probability_dtype,
                scale_blocks=scale_blocks,
            )

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", DraftRound)
    monkeypatch.setattr(packed_speculation, "PreparedPackedSpeculativeRound", Packed)
    monkeypatch.setattr(packed_speculation, "PreparedSplitProposalRound", SplitProposal, raising=False)
    monkeypatch.setattr(packed_speculation, "PreparedSplitVerifyRound", SplitVerify, raising=False)
    monkeypatch.setattr(packed_speculation, "SplitProposalStorage", SplitStorage, raising=False)

    def register(config, *, dual=False):
        constructed.clear()
        records, buffers, host_allocations = [], {}, []

        def host_allocate(name, shape, dtype):
            value = torch.zeros(shape, dtype=dtype)
            handle = SimpleNamespace(name=name, shape=shape, dtype=dtype, device_view=value, host_view=value)
            host_allocations.append((name, shape, dtype))
            return handle

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None,
                confidence_width=None):
            resolved_cw = (
                (draft_tokens if "speculative_prefix_limits" in fields else 0)
                if confidence_width is None
                else confidence_width
            )
            records.append((name, forward, GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=resolved_cw)))

        requests = SimpleNamespace(grammar_mask=torch.empty((1, 4040), dtype=torch.int32))
        from hyperflare_recipes.recipes.deepseek41.bootstrap import (
            _SharedSplitBuffers,
            _prepare_speculation_catalogs,
        )

        shared_buffers = _SharedSplitBuffers()
        if dual:
            wide_owner = SimpleNamespace(requests=requests, vocabulary_parallel_sampling=False)
            narrow_owner = SimpleNamespace(
                requests=requests,
                vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
            )
            confidence = _prepare_speculation_catalogs(
                config, wide_owner, narrow_owner,
                add=add, buffers=buffers, requests=requests,
                forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
                host_allocate=host_allocate, device="cpu",
                shared_buffers=shared_buffers,
            )
            return (
                records,
                buffers,
                shared_buffers.device_resources,
                shared_buffers.host_resources,
                list(constructed),
                host_allocations,
            )

        owner = SimpleNamespace(requests=requests, vocabulary_parallel_sampling=True)
        confidence = _prepare_speculation_catalog(
            config,
            owner if config.dspark else None,
            add=add,
            buffers=buffers,
            forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
            host_allocate=host_allocate,
            device="cpu",
            shared_buffers=shared_buffers,
        )
        if confidence is not None:
            assert confidence.device_view is buffers["proposal_confidence"]
            assert confidence.host_view.shape == (2, config.request_capacity, config.draft_tokens)
        return (
            records,
            buffers,
            (shared_buffers.storages[0] if shared_buffers.storages else None),
            list(constructed),
            host_allocations,
        )

    return register


def test_default_catalog_contains_only_packed_rounds_and_width_one_continuations(register_catalog):
    config = PreparationConfig()
    assert (config.max_active, config.prefill_chunk_size, config.draft_tokens,
            config.speculative_token_capacity) == (32, 4096, 5, 128)
    records, buffers, storage, constructed, hosts = register_catalog(config)
    capacities = defaultdict(list)
    for name, forward, signature in records:
        assert signature.speculation_enabled
        if "speculative_prefix_limits" in signature.inputs:
            capacities[signature.batch_capacity].append(signature.packed_token_capacity)
            expected_drafts = _packed_proposal_depth(
                signature.batch_capacity, signature.packed_token_capacity, 5
            )
            assert signature.token_capacity == 6 and signature.draft_tokens == expected_drafts
            assert signature.confidence_width == expected_drafts
            assert forward.source.batch == signature.batch_capacity
            assert forward.source.width == expected_drafts + 1
            assert forward.target.width == expected_drafts + 1
            assert "query_lengths" not in signature.inputs
            assert "speculative_prefix_limits" in signature.inputs
            assert forward.prefix_limits is buffers["speculative_prefix_limits"]
        else:
            assert signature.kind == "speculative" and signature.token_capacity == 1
            assert "query_lengths" in signature.inputs
            assert signature.packed_token_capacity == signature.batch_capacity
    assert {(batch, tokens) for batch, values in capacities.items() for tokens in values} == set(config.packed_speculative_shapes)
    assert sum(map(len, capacities.values())) == 64
    assert sorted(capacities[1]) == [2, 3, 4, 5, 6]
    expected_min = {1: 2, 2: 4, 4: 6, 6: 12, 8: 12, 16: 24, 32: 48}
    for batch, physical in capacities.items():
        assert min(physical) == expected_min[batch]
        assert max(physical) == min(128, batch * 6)
    assert len(records) == 71
    assert len({name for name, _, _ in records}) == len(records)
    targets = [round for round in constructed if not round.options.get("generate_proposals", True)]
    assert {(round.batch, round.options["target_token_capacity"]) for round in targets} == set(config.packed_speculative_shapes)
    assert {s.batch_capacity for _, _, s in records if s.kind == "speculative"} == {1, 2, 4, 6, 8, 16, 32}
    assert all(not name.startswith(("proposal", "verification")) for name, _, _ in records)
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    expected_proposal_pairs = {
        (batch, _packed_proposal_depth(batch, packed_tokens, 5))
        for batch, packed_tokens in config.packed_speculative_shapes
    }
    assert {(round.batch, round.width - 1) for round in proposals} == expected_proposal_pairs
    assert len(proposals) == len(expected_proposal_pairs) and all(round.prepared for round in proposals)
    full_drafts = {round.batch: round.draft for round in proposals if round.width == 6}
    for round in proposals:
        if round.width < 6:
            assert round.options.get("draft_backbone") is full_drafts[round.batch]
        else:
            assert "draft_backbone" not in round.options
    assert hosts == [("proposal_confidence", (2, 32, 5), torch.float32)]
    assert storage is None


def test_small_physical_budget_keeps_every_width_one_batch(register_catalog):
    from dataclasses import replace

    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, speculation=replace(base.parameters.speculation, token_capacity=6)))
    records, _, _, constructed, _ = register_catalog(config)
    packed = [(forward, s) for _, forward, s in records if "speculative_prefix_limits" in s.inputs]
    assert {(s.batch_capacity, s.packed_token_capacity) for _, s in packed} == {
        (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 4), (2, 5), (2, 6), (4, 6),
    }
    assert {s.batch_capacity for _, _, s in records if s.kind == "speculative"} == {1, 2, 4, 6, 8, 16, 32}
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    assert {round.batch for round in proposals} == {1, 2, 4}
    batch4_packed = [(forward, s) for forward, s in packed if s.batch_capacity == 4]
    assert {(s.packed_token_capacity, s.draft_tokens) for _, s in batch4_packed} == {(6, 5)}
    for forward, signature in packed:
        assert forward.source.width == forward.target.width == signature.draft_tokens + 1
        assert forward.target.options["reported_verification_width"] == signature.token_capacity
    batch4_proposals = {round.width - 1: round for round in proposals if round.batch == 4}
    assert set(batch4_proposals) == {5}
    assert "draft_backbone" not in batch4_proposals[5].options


def test_packed_catalog_skips_unused_full_depth_proposal_when_widest_below_draft_tokens(register_catalog):
    # A tight packed shape subset with max packed_tokens=6 and draft_tokens=7 (logical width 8)
    # caps effective depth at 5 and must not prepare an unused (4, 7) full-depth proposal.
    config = SimpleNamespace(
        dspark=True,
        is_dfly2=False,
        max_active=4,
        request_capacity=4,
        draft_tokens=7,
        speculative_widths=(1, 2, 3, 4, 5, 6, 7, 8),
        speculative_shapes=((4, 1),),
        packed_speculative_shapes=((4, 5), (4, 6)),
    )
    records, _, _, constructed, _ = register_catalog(config)
    proposals = [round for round in constructed if round.options.get("proposal_only")]
    assert {(round.batch, round.width - 1) for round in proposals} == {(4, 4), (4, 5)}
    by_depth = {round.width - 1: round for round in proposals}
    assert "draft_backbone" not in by_depth[5].options
    assert by_depth[4].options.get("draft_backbone") is by_depth[5].draft
    packed = [(forward, s) for _, forward, s in records if "speculative_prefix_limits" in s.inputs]
    assert {(s.packed_token_capacity, s.draft_tokens) for _, s in packed} == {(5, 4), (6, 5)}
    for forward, signature in packed:
        assert signature.token_capacity == 8
        assert forward.source.width == forward.target.width == signature.draft_tokens + 1
        assert forward.target.options["reported_verification_width"] == 8


@pytest.mark.parametrize("adaptive", [True, False])
def test_zero_drafts_retains_dspark_context_without_proposal_storage(register_catalog, adaptive):
    from dataclasses import replace
    from ignition.parameters import SpeculationParameters

    base = PreparationConfig()
    spec = SpeculationParameters(draft_tokens=0, max_draft_tokens=7, adaptive=adaptive, token_capacity=128)
    config = replace(base, parameters=replace(base.parameters, speculation=spec))
    assert not config.packed_verification
    assert config.draft_prefix_selection == "cpu"
    records, buffers, storage, constructed, hosts = register_catalog(config)
    assert len(records) == 7 and len(constructed) == 7
    assert all(s.kind == "speculative" and s.token_capacity == 1 for _, _, s in records)
    assert buffers == {} and storage is None and hosts == []


def test_no_mtp_omits_the_dspark_catalog(register_catalog):
    from dataclasses import replace

    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, speculation=None))
    assert config.speculative_shapes == () and config.draft_tokens == 0
    assert not config.packed_verification
    assert register_catalog(config) == ([], {}, None, [], [])


@pytest.mark.parametrize("mutator", [
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, draft_prefix_selection="cpu"))),
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, packed_verification=False, draft_prefix_selection="cpu"))),
    lambda c: replace(c, parameters=replace(c.parameters, speculation=replace(c.parameters.speculation, adaptive=False, draft_prefix_selection="cpu"))),
    lambda c: replace(c, speculation_reference_graphs=True),
])
def test_positive_dspark_rejects_other_catalogs(mutator):
    from dataclasses import replace

    base = PreparationConfig()
    with pytest.raises(ValueError, match="requires (packed GPU|adaptive packed GPU)"):
        mutator(base)


def test_invalid_prefix_selection_is_rejected():
    from dataclasses import replace

    base = PreparationConfig()
    with pytest.raises(ValueError, match="draft prefix selection must be cpu or gpu"):
        replace(base.parameters.speculation, draft_prefix_selection="automatic")


def test_gpu_prefix_selection_requires_positive_draft_depth():
    from ignition.parameters import SpeculationParameters

    with pytest.raises(ValueError, match="GPU draft prefix selection requires"):
        SpeculationParameters(draft_tokens=0, packed_verification=True, draft_prefix_selection="gpu")


@pytest.mark.parametrize("schedule", ["split", "both"])
def test_split_speculative_schedule_emits_paired_proposal_and_verify_graphs(register_catalog, schedule):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _speculative_packed_graph_count

    base = PreparationConfig()
    config = replace(base, parameters=replace(base.parameters, speculative_schedule=schedule))
    records, buffers, storage, constructed, _ = register_catalog(config)
    assert storage is not None
    assert storage.max_width == max(config.speculative_widths)
    names = [name for name, _, _ in records]
    assert len(names) == len(set(names))
    fused = [(n, s) for n, _, s in records if n.startswith("packed-speculative")]
    proposals = [(n, s) for n, _, s in records if n.startswith("packed-proposal")]
    verifiers = [(n, s) for n, _, s in records if n.startswith("packed-verify")]
    expected_batches = {batch for batch, _ in config.packed_speculative_shapes}
    assert len(proposals) == len(expected_batches)
    assert len(verifiers) == len(config.packed_speculative_shapes)
    assert len(fused) + len(proposals) + len(verifiers) == _speculative_packed_graph_count(
        config.packed_speculative_shapes, schedule
    )
    split_targets = [round_ for round_ in constructed if round_.name.startswith("split-verification")]
    proposal_rounds = [round_ for round_ in constructed if round_.options.get("proposal_only")]
    if schedule == "split":
        assert fused == []
        assert len(split_targets) == len(config.packed_speculative_shapes)
        assert {(r.batch, r.width - 1) for r in proposal_rounds} == {
            (batch, config.draft_tokens) for batch in expected_batches
        }
    else:
        assert len(fused) == len(config.packed_speculative_shapes)
        assert split_targets == []
        targets = {
            (s.batch_capacity, s.packed_token_capacity): f.target
            for n, f, s in records
            if n.startswith("packed-speculative")
        }
        for n, forward, s in records:
            if n.startswith("packed-verify"):
                assert forward.target is targets[(s.batch_capacity, s.packed_token_capacity)]
    for _, sig in proposals:
        assert sig.packed_token_capacity == sig.batch_capacity
        assert sig.draft_tokens == config.draft_tokens
        assert sig.confidence_width == config.draft_tokens
        assert "speculative_prefix_limits" in sig.inputs
        assert "query_lengths" not in sig.inputs
    for _, sig in verifiers:
        assert sig.draft_tokens == config.draft_tokens
        assert sig.confidence_width == 0
        assert "speculative_prefix_limits" in sig.inputs
        assert "query_lengths" not in sig.inputs
    assert "proposal_confidence" in buffers
    assert "speculative_prefix_limits" in buffers
    assert "packed_grammar_drafts" not in buffers and "packed_grammar_mask" not in buffers


@pytest.mark.parametrize("schedule", ["split", "both"])
@pytest.mark.parametrize("split_drafts", [0, 3, 7])
def test_uniform_split_depth_preserves_fused_geometry_and_filters_split_shapes(
    register_catalog, schedule, split_drafts,
):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _speculative_packed_graph_count
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    params = replace(
        RECIPE.parameters,
        speculative_schedule=schedule,
        split_speculative_drafts=split_drafts,
    )
    config = PreparationConfig(parameters=params)
    assert config.draft_tokens == 7 and max(config.speculative_widths) == 8
    records, _, storage, constructed, hosts = register_catalog(config)
    depth = split_drafts or config.draft_tokens
    width = depth + 1
    legal = tuple(
        shape for shape in config.packed_speculative_shapes
        if not split_drafts or shape[1] <= shape[0] * width
    )
    legal_batches = {batch for batch, _ in legal}
    assert (storage.max_width, storage.max_batch) == (width, max(legal_batches))
    assert hosts == [("proposal_confidence", (2, config.request_capacity, 7), torch.float32)]

    proposals = [(n, f, s) for n, f, s in records if n.startswith("packed-proposal")]
    verifiers = [(n, f, s) for n, f, s in records if n.startswith("packed-verify")]
    fused = [(n, f, s) for n, f, s in records if n.startswith("packed-speculative")]
    assert {n for n, _, _ in proposals} == {
        f"packed-proposal{batch}x{width}-drafts{depth}" for batch in legal_batches
    }
    assert {n for n, _, _ in verifiers} == {
        f"packed-verify{batch}x{width}-drafts{depth}-tokens{packed}"
        for batch, packed in legal
    }
    for name, forward, signature in proposals:
        assert (signature.token_capacity, signature.draft_tokens) == (width, depth)
        assert signature.confidence_width == depth
        assert forward.source.width == width
        assert forward.source.name == f"proposal{signature.batch_capacity}x{width}"
    for name, forward, signature in verifiers:
        assert (signature.token_capacity, signature.draft_tokens) == (width, depth)
        assert signature.confidence_width == 0
        assert forward.proposal_width == width
        assert forward.target.options["reported_verification_width"] == width
        assert forward.target.width == min(depth, signature.packed_token_capacity - 1) + 1
        assert forward.target.options["target_token_capacity"] == signature.packed_token_capacity

    expected_count = len(legal_batches) + len(legal) + (len(config.packed_speculative_shapes) if schedule == "both" else 0)
    assert len(fused) + len(proposals) + len(verifiers) == expected_count
    assert expected_count == _speculative_packed_graph_count(
        config.packed_speculative_shapes, schedule, legal,
    )
    split_sources = [forward.source for _, forward, _ in proposals]
    if schedule == "split":
        assert fused == []
        prepared_sources = [round_ for round_ in constructed if round_.options.get("proposal_only")]
        assert {(round_.batch, round_.width) for round_ in prepared_sources} == {
            (batch, width) for batch in legal_batches
        }
    else:
        assert len(fused) == len(config.packed_speculative_shapes)
        assert all(s.token_capacity == 8 for _, _, s in fused)
        assert {
            (s.batch_capacity, s.packed_token_capacity) for _, _, s in fused
        } == set(config.packed_speculative_shapes)
        fused_targets = {
            (s.batch_capacity, s.packed_token_capacity): f.target for _, f, s in fused
        }
        for _, forward, signature in verifiers:
            if depth != config.draft_tokens:
                assert forward.target is not fused_targets[(signature.batch_capacity, signature.packed_token_capacity)]
            else:
                assert forward.target is fused_targets[(signature.batch_capacity, signature.packed_token_capacity)]
        assert all(source.width == width for source in split_sources)
        assert any(
            round_.options.get("proposal_only") and round_.width == 8
            for round_ in constructed
        )


@pytest.mark.parametrize("schedule", ["split", "both"])
@pytest.mark.parametrize("split_drafts", [0, 3])
def test_dfly2_split_prepares_resolved_depth(register_catalog, split_drafts, schedule):
    depth = split_drafts or 5
    config = SimpleNamespace(
        dspark=True,
        is_dfly2=True,
        max_active=4,
        request_capacity=4,
        draft_tokens=5,
        split_speculative_drafts=split_drafts,
        speculative_schedule=schedule,
        packed_grammar_mask=False,
        speculative_widths=(1, 2, 3, 4, 5, 6),
        speculative_shapes=((4, 1),),
        packed_speculative_shapes=((4, 6), (4, 24)),
    )
    records, _, storage, constructed, _ = register_catalog(config)
    sources = [round_ for round_ in constructed if round_.options.get("proposal_only")]
    expected_source_widths = {depth + 1}
    if schedule == "both" and split_drafts:
        expected_source_widths.add(config.draft_tokens + 1)
    assert {(round_.batch, round_.width) for round_ in sources} == {
        (4, width) for width in expected_source_widths
    }
    fused = [record for record in records if record[0].startswith("packed-speculative")]
    assert len(fused) == (2 if schedule == "both" else 0)
    proposals = [(n, s) for n, _, s in records if n.startswith("packed-proposal")]
    verifiers = [(n, s) for n, _, s in records if n.startswith("packed-verify")]
    assert len(proposals) == 1
    assert proposals[0][0] == f"packed-proposal4x{depth + 1}-drafts{depth}"
    assert storage.max_width == depth + 1
    expected_packed = {6} if split_drafts else {6, 24}
    assert {s.packed_token_capacity for _, s in verifiers} == expected_packed
    for name, signature in verifiers:
        assert name == f"packed-verify4x{depth + 1}-drafts{depth}-tokens{signature.packed_token_capacity}"
        assert signature.token_capacity == depth + 1 and signature.draft_tokens == depth


@pytest.mark.parametrize("split_drafts", [0, 3])
def test_packed_grammar_mask_publishes_drafts_and_binds_only_split_verifiers(register_catalog, split_drafts):
    from ignition.preparation import contract as prep_contract

    base = PreparationConfig()
    config = replace(
        base,
        parameters=replace(
            base.parameters,
            speculative_schedule="both",
            split_speculative_drafts=split_drafts,
            vocabulary_parallel_sampling=True,
            packed_grammar_mask=True,
        ),
    )
    records, buffers, storage, _, hosts = register_catalog(config)
    depth, width = split_drafts or config.draft_tokens, storage.max_width
    assert width == depth + 1
    drafts, mask = buffers["packed_grammar_drafts"], buffers["packed_grammar_mask"]
    assert ("packed_grammar_drafts", (storage.max_batch, depth), torch.int32) in hosts
    assert mask.shape == (storage.max_batch, width, 4040)
    assert mask.dtype == torch.int32 and mask.is_contiguous() and not mask.any()
    known_spec_inputs = prep_contract.text_inputs("speculative")
    assert "packed_grammar_mask" not in known_spec_inputs
    contracts = {
        entry["graph"]: entry
        for entry in prep_contract.graph_contracts(
            {name: sig for name, _, sig in records},
            {"speculative": known_spec_inputs},
            continuation=prep_contract.state_view("state_pool", 64),
            pending=prep_contract.state_view("request_pending_token", 8),
        )
    }
    for name, forward, signature in records:
        batch = signature.batch_capacity
        assert "packed_grammar_drafts" not in signature.inputs
        assert ("packed_grammar_mask" in signature.inputs) == name.startswith("packed-verify")
        contract_buffers = {entry["buffer"] for entry in contracts[name]["inputs"]}
        # packed_grammar_mask is a transport-level ExecutionManifest input_binding (like logprob_*),
        # intentionally omitted from ModelContract.graphs[].inputs to keep the Protobuf schema unchanged.
        assert "packed_grammar_mask" not in contract_buffers
        assert "packed_grammar_drafts" not in contract_buffers
        assert contract_buffers <= set(signature.inputs)
        if name.startswith("packed-proposal"):
            assert forward.grammar_drafts.data_ptr() == drafts.data_ptr()
            assert forward.grammar_drafts.shape == (batch, depth)
        elif name.startswith("packed-verify"):
            prepared_mask = forward.target.options["packed_grammar_mask"]
            assert prepared_mask.data_ptr() == mask.data_ptr()
            assert prepared_mask.shape == (batch, width, 4040)
            assert prepared_mask.stride() == mask.stride()
            expected_width = (
                width
                if batch > 1
                else _packed_proposal_depth(batch, signature.packed_token_capacity, depth) + 1
            )
            assert forward.target.width == expected_width
        elif name.startswith("packed-speculative"):
            assert forward.target.options.get("packed_grammar_mask") is None


@pytest.mark.parametrize("split_drafts", [0, 3])
def test_dual_catalog_dp_ep_shares_packed_grammar_buffers_with_disjoint_split_storage(
    monkeypatch, register_catalog, split_drafts,
):
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _speculative_packed_graph_count
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = replace(
        RECIPE.parameters,
        dp_ep=True,
        max_concurrency_per_rank=64,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculative_schedule="split",
        split_speculative_drafts=split_drafts,
        packed_grammar_mask=True,
        speculation=replace(RECIPE.parameters.speculation, token_capacity=256, graph_budget=38),
    )
    config = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    records, buffers, split_storage, split_hosts, _, hosts = register_catalog(config, dual=True)
    depth = split_drafts or config.draft_tokens
    width = depth + 1
    wide_legal = tuple(
        shape for shape in config.packed_speculative_shapes
        if not split_drafts or shape[1] <= shape[0] * width
    )
    narrow_legal = tuple(
        shape for shape in config.narrow_packed_speculative_shapes
        if not split_drafts or shape[1] <= shape[0] * width
    )
    wide_max_batch = max(batch for batch, _ in wide_legal)
    narrow_max_batch = max(batch for batch, _ in narrow_legal)
    shared_max_batch = max(wide_max_batch, narrow_max_batch)
    assert hosts.count(("proposal_confidence", (2, 64, 7), torch.float32)) == 1
    assert hosts.count(("packed_grammar_drafts", (shared_max_batch, depth), torch.int32)) == 1
    assert len(split_hosts) == 1 and split_hosts[0].device_view is buffers["packed_grammar_drafts"]
    mask = buffers["packed_grammar_mask"]
    assert mask.shape == (shared_max_batch, width, 4040) and mask.dtype == torch.int32 and not mask.any()
    storage_objs = [item for item in split_storage if not isinstance(item, torch.Tensor)]
    assert len(storage_objs) == 2
    wide_storage, narrow_storage = storage_objs
    assert wide_storage is not narrow_storage
    assert (wide_storage.max_batch, wide_storage.max_width, wide_storage.vocab_shard, wide_storage.mass_blocks) == (
        wide_max_batch, width, 129280, None,
    )
    assert (narrow_storage.max_batch, narrow_storage.max_width, narrow_storage.vocab_shard, narrow_storage.mass_blocks) == (
        narrow_max_batch, width, 32320, 127,
    )
    assert sum(1 for item in split_storage if item is mask) == 1

    wide_split = [(n, f, s) for n, f, s in records if n.startswith(("packed-proposal", "packed-verify"))]
    narrow_split = [(n, f, s) for n, f, s in records if n.startswith(("narrow-packed-proposal", "narrow-packed-verify"))]
    assert len(wide_split) == _speculative_packed_graph_count(
        config.packed_speculative_shapes, "split", wide_legal,
    )
    assert len(narrow_split) == _speculative_packed_graph_count(
        config.narrow_packed_speculative_shapes, "split", narrow_legal,
    )
    drafts = buffers["packed_grammar_drafts"]
    for group, expected_storage in ((wide_split, wide_storage), (narrow_split, narrow_storage)):
        for name, forward, sig in group:
            assert forward.storage is expected_storage
            assert sig.token_capacity == width and sig.draft_tokens == depth
            assert "packed_grammar_drafts" not in sig.inputs
            if "packed-proposal" in name:
                assert sig.confidence_width == depth and sig.packed_token_capacity == sig.batch_capacity
                assert "packed_grammar_mask" not in sig.inputs
                assert forward.grammar_drafts.data_ptr() == drafts.data_ptr()
                assert forward.grammar_drafts.shape == (sig.batch_capacity, depth)
            else:
                assert sig.confidence_width == 0
                assert "packed_grammar_mask" in sig.inputs
                assert forward.target.options["packed_grammar_mask"].data_ptr() == mask.data_ptr()
                assert forward.target.options["packed_grammar_mask"].shape == (sig.batch_capacity, width, 4040)


def test_split_schedule_and_packed_grammar_parameter_contracts(tmp_path):
    from ignition.parameters import EXPLICIT_FLAGS_ATTR, ParameterContext, ParameterScope, SpeculationParameters
    from ignition.planning import UsageError

    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.sm103 import ExpertPlacement, SM103Config

    base = RECIPE.parameters
    ctx = ParameterContext(
        world_size=4,
        gpus=(SimpleNamespace(capability=(12, 0)),) * 4,
        defaults=RECIPE.parameters,
    )
    assert base.speculative_schedule == "fused"
    assert base.split_speculative_drafts == 0
    assert base.packed_grammar_mask is False
    assert "speculative_schedule" not in base.to_dict(ctx)
    assert "split_speculative_drafts" not in base.to_dict(ctx)
    assert "packed_grammar_mask" not in base.to_dict(ctx)
    default_manifest = {k for k, _, _ in base.manifest_parameters(ctx)}
    assert "speculative_schedule" not in default_manifest
    assert "split_speculative_drafts" not in default_manifest
    assert "packed_grammar_mask" not in default_manifest
    assert all("split speculative drafts" not in part for part in base.status_parts(ctx))
    default_repro = base.reproduction_args(ctx)
    assert "--split-speculative-drafts" not in default_repro

    enabled = replace(
        base,
        speculative_schedule="split",
        split_speculative_drafts=3,
        packed_grammar_mask=True,
    )
    assert enabled.to_dict(ctx)["speculative_schedule"] == "split"
    assert enabled.to_dict(ctx)["split_speculative_drafts"] == 3
    assert enabled.to_dict(ctx)["packed_grammar_mask"] is True
    manifest = {k: (scope, val) for k, scope, val in enabled.manifest_parameters(ctx)}
    assert manifest["speculative_schedule"] == (ParameterScope.COMBINE, "split")
    assert manifest["split_speculative_drafts"] == (ParameterScope.COMBINE, 3)
    assert manifest["packed_grammar_mask"] == (ParameterScope.COMBINE, True)
    repro = enabled.reproduction_args(ctx)
    assert "--speculative-schedule" in repro and "split" in repro and "--packed-grammar-mask" in repro
    split_flag = repro.index("--split-speculative-drafts")
    assert repro[split_flag + 1] == "3"
    status = enabled.status_parts(ctx)
    assert "speculative schedule (split)" in status
    assert "split speculative drafts (3)" in status
    assert "per-position split grammar mask" in status
    enabled.validate(ctx)

    stripped = enabled.without_speculation()
    assert stripped.speculative_schedule == "fused" and stripped.packed_grammar_mask is False
    assert stripped.split_speculative_drafts == 0

    with pytest.raises(ValueError, match="speculative_schedule"):
        replace(base, speculative_schedule="invalid")
    for invalid_depth in (-1, 1.5, True):
        with pytest.raises(ValueError, match="--split-speculative-drafts must be a non-negative integer"):
            replace(base, split_speculative_drafts=invalid_depth)
    with pytest.raises(ValueError, match="cannot exceed configured draft_tokens"):
        replace(base, split_speculative_drafts=base.speculation.draft_tokens + 1)
    with pytest.raises(ValueError, match="requires --speculative-schedule split or both"):
        replace(base, split_speculative_drafts=3)
    invalid_validate = replace(base)
    object.__setattr__(invalid_validate, "split_speculative_drafts", -1)
    with pytest.raises(UsageError, match="--split-speculative-drafts must be a non-negative integer"):
        invalid_validate.validate(ctx)
    inert_validate = replace(base)
    object.__setattr__(inert_validate, "split_speculative_drafts", 3)
    with pytest.raises(UsageError, match="requires --speculative-schedule split or both"):
        inert_validate.validate(ctx)
    with pytest.raises(TypeError, match="packed_grammar_mask"):
        replace(base, speculative_schedule="split", packed_grammar_mask=1)
    with pytest.raises(ValueError, match="--packed-grammar-mask requires"):
        replace(base, speculative_schedule="fused", packed_grammar_mask=True)
    with pytest.raises(ValueError, match="positive learned draft depth"):
        replace(base, speculative_schedule="split", speculation=None)
    with pytest.raises(ValueError, match="positive learned draft depth"):
        replace(base, speculative_schedule="both", speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7))

    bad_depth_args = SimpleNamespace(split_speculative_drafts=-1)
    setattr(
        bad_depth_args,
        EXPLICIT_FLAGS_ATTR,
        {"split_speculative_drafts": "--split-speculative-drafts"},
    )
    with pytest.raises(UsageError, match="--split-speculative-drafts must be a non-negative integer"):
        base.resolve(bad_depth_args, None, "deepseek-v4.1-flash", ctx)

    bad_args = SimpleNamespace(packed_grammar_mask=True)
    setattr(bad_args, EXPLICIT_FLAGS_ATTR, {"packed_grammar_mask": "--packed-grammar-mask"})
    with pytest.raises(UsageError, match="--packed-grammar-mask requires"):
        base.resolve(bad_args, None, "deepseek-v4.1-flash", ctx)

    plain_args = SimpleNamespace(no_mtp=True)
    setattr(plain_args, EXPLICIT_FLAGS_ATTR, {"no_mtp": "--no-mtp"})
    plain = base.resolve(plain_args, None, "deepseek-v4.1-flash", ctx)
    assert plain.speculation is None
    assert "--split-speculative-drafts" not in plain.reproduction_args(ctx)

    no_mtp_args = SimpleNamespace(no_mtp=True, speculative_schedule="split")
    setattr(no_mtp_args, EXPLICIT_FLAGS_ATTR, {"no_mtp": "--no-mtp", "speculative_schedule": "--speculative-schedule"})
    with pytest.raises(UsageError, match="--no-mtp"):
        base.resolve(no_mtp_args, None, "deepseek-v4.1-flash", ctx)

    zero_draft_args = SimpleNamespace(speculative_schedule="split", mtp_draft_tokens=0)
    setattr(
        zero_draft_args,
        EXPLICIT_FLAGS_ATTR,
        {"speculative_schedule": "--speculative-schedule", "mtp_draft_tokens": "--mtp-draft-tokens"},
    )
    with pytest.raises(UsageError, match="positive learned draft depth"):
        base.resolve(zero_draft_args, None, "deepseek-v4.1-flash", ctx)

    # Config-supplied speculative_schedule="split" must merge before cross-field validation
    # so CLI --packed-grammar-mask alone is accepted rather than rejected against default "fused".
    from dataclasses import dataclass as _dataclass
    from ignition.parameters import param as _param

    @_dataclass(frozen=True)
    class _ConfigBackedDeepSeek41Params(type(base)):
        speculative_schedule: str = _param(
            "fused",
            flag="--speculative-schedule",
            group="advanced options",
            choices=("fused", "split", "both"),
            scope=ParameterScope.COMBINE,
            config_key="preparation.speculative_schedule",
            requires_speculation=True,
            in_dict=False,
        )

    cfg_base = _ConfigBackedDeepSeek41Params(
        max_concurrency=base.max_concurrency,
        max_concurrency_limit=base.max_concurrency_limit,
        prefill_chunk=base.prefill_chunk,
        speculation=base.speculation,
        vision=base.vision,
        prompt_logprobs=base.prompt_logprobs,
    )
    fake_cfg = SimpleNamespace(
        reserve_bytes=0,
        get=lambda key: SimpleNamespace(
            source="config" if key == "preparation.speculative_schedule" else "default",
            value="split" if key == "preparation.speculative_schedule" else None,
        ),
        max_concurrency=lambda alias, default: SimpleNamespace(source="recipe", value=default),
    )
    cfg_args = SimpleNamespace(packed_grammar_mask=True)
    setattr(cfg_args, EXPLICIT_FLAGS_ATTR, {"packed_grammar_mask": "--packed-grammar-mask"})
    resolved_cfg = cfg_base.resolve(cfg_args, fake_cfg, "deepseek-v4.1-flash", ctx)
    assert resolved_cfg.speculative_schedule == "split"
    assert resolved_cfg.packed_grammar_mask is True

    sm103_ctx = ParameterContext(world_size=1, gpus=(SimpleNamespace(capability=(10, 3)),))
    with pytest.raises(UsageError, match="SM103.*--speculative-schedule"):
        enabled.validate(sm103_ctx)
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _default_parameters

    sm103_cfg = SM103Config(placements=(("layer0", ExpertPlacement(experts=1, host=(), hbm=(0,))),))
    sm103_params = replace(_default_parameters(), speculative_schedule="split", packed_grammar_mask=True)
    with pytest.raises(ValueError, match="SM103.*--speculative-schedule"):
        PreparationConfig(devices=(0,), kernel_cache=str(tmp_path), parameters=sm103_params, sm103=sm103_cfg)


def test_dual_catalog_dp_ep_world8_full_vocab_narrow_and_shared_buffer_guards(monkeypatch, register_catalog):
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    params = replace(
        RECIPE.parameters,
        dp_ep=True,
        max_concurrency_per_rank=32,
        dp_ep_narrow_max_fleet_concurrency=16,
        speculative_schedule="split",
        packed_grammar_mask=True,
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(8)))
    assert cfg.narrow_vocabulary_parallel_sampling is False
    _, buffers, split_storage, _, _, _ = register_catalog(cfg, dual=True)
    storage_objs = [item for item in split_storage if not isinstance(item, torch.Tensor)]
    assert [(s.max_batch, s.vocab_shard, s.mass_blocks) for s in storage_objs] == [
        (32, 129280, None),
        (16, 129280, None),
    ]
    assert buffers["packed_grammar_drafts"].shape == (32, 7)
    assert buffers["packed_grammar_mask"].shape == (32, 8, 4040)

    from hyperflare_recipes.recipes.deepseek41.bootstrap import _SharedSplitBuffers

    requests = SimpleNamespace(grammar_mask=torch.empty((1, 4040), dtype=torch.int32))
    owner = SimpleNamespace(requests=requests, vocabulary_parallel_sampling=False)
    with pytest.raises(ValueError, match="provided together"):
        _prepare_speculation_catalog(
            cfg, owner,
            add=lambda *a, **kw: None, buffers={},
            forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
            host_allocate=lambda n, s, d: SimpleNamespace(device_view=torch.zeros(s, dtype=d)),
            device="cpu",
            shared_buffers=_SharedSplitBuffers(grammar_drafts=torch.zeros((32, 7), dtype=torch.int32)),
        )
    with pytest.raises(ValueError, match="shared packed_grammar_drafts"):
        _prepare_speculation_catalog(
            cfg, owner,
            add=lambda *a, **kw: None, buffers={},
            forward_inputs=("row_slot_ids", "query_lengths", "request_state_rows"),
            host_allocate=lambda n, s, d: SimpleNamespace(device_view=torch.zeros(s, dtype=d)),
            device="cpu",
            shared_buffers=_SharedSplitBuffers(
                grammar_drafts=torch.zeros((16, 7), dtype=torch.int32),
                grammar_mask=torch.zeros((32, 8, 4040), dtype=torch.int32),
            ),
        )


def test_adjust_weights_bytes_accounts_for_split_storage_and_packed_grammar_mask(monkeypatch):
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.components.packed_speculation import SplitProposalStorage
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, DeepSeek41Parameters

    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    base = RECIPE.parameters
    ctx4 = ParameterContext(world_size=4, gpus=(SimpleNamespace(capability=(12, 0)),) * 4)
    seed_bytes = 100 << 20

    # Default fused schedule adds zero split bytes.
    fused_bytes = base.adjust_weights_bytes(seed_bytes, ctx4)
    assert fused_bytes == seed_bytes

    # Single-catalog TP full-vocabulary split schedule adds exact block-scaled BF16 SplitProposalStorage bytes.
    tp_split = replace(base, speculative_schedule="split")
    tp_cfg = PreparationConfig(parameters=tp_split, devices=(0, 1, 2, 3))
    tp_max_b = max(b for b, _ in tp_cfg.packed_speculative_shapes)
    expected_tp_storage = SplitProposalStorage.allocate(
        tp_max_b, 8, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    assert tp_split.adjust_weights_bytes(seed_bytes, ctx4) - fused_bytes == expected_tp_storage.nbytes

    # NVFP4 Markov head stays on FP32 probabilities (cannot use fused BF16/FP8 Markov block-scaled kernel).
    from hyperflare_recipes.recipes.deepseek41.recipe import DraftQuantizationParameters

    tp_nvfp4_fused = replace(
        base,
        draft_quantization=DraftQuantizationParameters(markov_head_quantization="nvfp4"),
    )
    tp_nvfp4_split = replace(tp_nvfp4_fused, speculative_schedule="split")
    expected_tp_fp32 = SplitProposalStorage.allocate(tp_max_b, 8, 129280, device="cpu")
    assert (
        tp_nvfp4_split.adjust_weights_bytes(seed_bytes, ctx4)
        - tp_nvfp4_fused.adjust_weights_bytes(seed_bytes, ctx4)
        == expected_tp_fp32.nbytes
    )

    # Shallow split storage uses W4 and only batches with legal filtered verifier shapes.
    tp_shallow = replace(tp_split, split_speculative_drafts=3)
    shallow_shapes = tuple(
        (batch, packed) for batch, packed in tp_cfg.packed_speculative_shapes
        if packed <= batch * 4
    )
    shallow_max_b = max(batch for batch, _ in shallow_shapes)
    expected_shallow_storage = SplitProposalStorage.allocate(
        shallow_max_b, 4, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    assert tp_shallow.adjust_weights_bytes(seed_bytes, ctx4) - fused_bytes == expected_shallow_storage.nbytes

    # Single-catalog TP vocabulary-parallel split + packed grammar mask keeps FP32 VP storage and tile_masses.
    tp_vp_mask = replace(
        base,
        vocabulary_parallel_sampling=True,
        speculative_schedule="both",
        packed_grammar_mask=True,
    )
    expected_vp_storage = SplitProposalStorage.allocate(tp_max_b, 8, 32320, device="cpu", mass_blocks=127)
    expected_mask_bytes = tp_max_b * 8 * 4040 * 4
    assert (
        tp_vp_mask.adjust_weights_bytes(seed_bytes, ctx4) - fused_bytes
        == expected_vp_storage.nbytes + expected_mask_bytes
    )

    # TP1 offload disables vocabulary-parallel sampling (bootstrap.py uses world_size > 1), using block-scaled BF16.
    ctx1 = ParameterContext(world_size=1, gpus=(SimpleNamespace(capability=(12, 0)),))
    tp1_fused = replace(
        base,
        tensor_parallel=1,
        vocabulary_parallel_sampling=True,
        tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True),
    )
    tp1_split = replace(tp1_fused, speculative_schedule="split")
    tp1_cfg = PreparationConfig(parameters=tp1_split, devices=(0,))
    tp1_max_b = max(b for b, _ in tp1_cfg.packed_speculative_shapes)
    expected_tp1_storage = SplitProposalStorage.allocate(
        tp1_max_b, 8, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    assert (
        tp1_split.adjust_weights_bytes(seed_bytes, ctx1) - tp1_fused.adjust_weights_bytes(seed_bytes, ctx1)
        == expected_tp1_storage.nbytes
    )

    # Dual-catalog DP-EP W=4 (wide full-vocab block-scaled BF16 + narrow FP32 VP) + packed grammar mask.
    dp_fused = replace(
        base,
        dp_ep=True,
        max_concurrency_per_rank=64,
        dp_ep_narrow_max_fleet_concurrency=32,
        speculation=replace(base.speculation, token_capacity=256, graph_budget=38),
    )
    dp_split = replace(dp_fused, speculative_schedule="split", packed_grammar_mask=True)
    dp_cfg = PreparationConfig(parameters=dp_split, devices=(0, 1, 2, 3))
    wide_b = max(b for b, _ in dp_cfg.packed_speculative_shapes)
    narrow_b = max(b for b, _ in dp_cfg.narrow_packed_speculative_shapes)
    expected_wide = SplitProposalStorage.allocate(
        wide_b, 8, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    expected_narrow_w4 = SplitProposalStorage.allocate(narrow_b, 8, 32320, device="cpu", mass_blocks=127)
    expected_dp_mask = max(wide_b, narrow_b) * 8 * 4040 * 4
    # Narrow FP32 probabilities alias raw bytes onto wide BF16 probabilities whenever wide.nbytes >= narrow.nbytes.
    assert (
        dp_split.adjust_weights_bytes(seed_bytes, ctx4) - dp_fused.adjust_weights_bytes(seed_bytes, ctx4)
        == expected_wide.nbytes + (expected_narrow_w4.nbytes - expected_narrow_w4.probabilities.nbytes) + expected_dp_mask
    )

    dp_shallow = replace(dp_split, split_speculative_drafts=3)
    shallow_wide = tuple(
        (batch, packed) for batch, packed in dp_cfg.packed_speculative_shapes
        if packed <= batch * 4
    )
    shallow_narrow = tuple(
        (batch, packed) for batch, packed in dp_cfg.narrow_packed_speculative_shapes
        if packed <= batch * 4
    )
    shallow_wide_b = max(batch for batch, _ in shallow_wide)
    shallow_narrow_b = max(batch for batch, _ in shallow_narrow)
    expected_shallow_wide = SplitProposalStorage.allocate(
        shallow_wide_b, 4, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    expected_shallow_narrow = SplitProposalStorage.allocate(
        shallow_narrow_b, 4, 32320, device="cpu", mass_blocks=127,
    )
    expected_shallow_mask = max(shallow_wide_b, shallow_narrow_b) * 4 * 4040 * 4
    assert (
        dp_shallow.adjust_weights_bytes(seed_bytes, ctx4) - dp_fused.adjust_weights_bytes(seed_bytes, ctx4)
        == expected_shallow_wide.nbytes
        + (expected_shallow_narrow.nbytes - expected_shallow_narrow.probabilities.nbytes)
        + expected_shallow_mask
    )

    # Dual-catalog DP-EP W=8 uses full-vocab block-scaled narrow storage, aliasing both probs and block scales onto wide.
    ctx8 = ParameterContext(world_size=8, gpus=(SimpleNamespace(capability=(12, 0)),) * 8)
    dp8_fused = replace(base, dp_ep=True, max_concurrency_per_rank=32, dp_ep_narrow_max_fleet_concurrency=16)
    dp8_split = replace(dp8_fused, speculative_schedule="split", packed_grammar_mask=True)
    expected_w8_wide = SplitProposalStorage.allocate(
        32, 8, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    expected_w8_narrow = SplitProposalStorage.allocate(
        16, 8, 129280, device="cpu", probability_dtype=torch.bfloat16, scale_blocks=1010,
    )
    expected_w8_mask = 32 * 8 * 4040 * 4
    assert (
        dp8_split.adjust_weights_bytes(seed_bytes, ctx8) - dp8_fused.adjust_weights_bytes(seed_bytes, ctx8)
        == expected_w8_wide.nbytes
        + (
            expected_w8_narrow.nbytes
            - expected_w8_narrow.probabilities.nbytes
            - expected_w8_narrow.probability_block_scales.nbytes
        )
        + expected_w8_mask
    )


def test_language_model_only_parameter_validation_and_weights_skip(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _default_parameters
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    assert RECIPE.parameters.vision.separable_encoder is True
    assert _default_parameters().vision.separable_encoder is True

    ctx = ParameterContext(world_size=4, recipe=RECIPE)
    lm_only = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
    )
    lm_only.validate(ctx)
    cfg = PreparationConfig(parameters=lm_only, devices=(0, 1, 2, 3))
    assert cfg.language_model_only is True
    assert cfg.image_concurrency == 0
    manifest_keys = {(k, s): v for k, s, v in lm_only.manifest_parameters(ctx)}
    assert manifest_keys[("language_model_only", ParameterScope.COMBINE)] is True
    assert manifest_keys[("image_concurrency", ParameterScope.DEPLOYMENT)] == 0

    bad = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True, image_concurrency=2),
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        bad.validate(ctx)

    # Verify ModelWeights.load honors language_model_only=True by skipping vision tensor loads completely.
    loaded_vision_names = []

    class DummyLoader:
        _sources = {
            "embed.weight": None,
            "norm.weight": None,
            "head.weight": None,
            "vision.encoder.weight": None,
            "aligner.proj.weight": None,
            "image_start": None,
        }

        def __init__(self, *args, **kwargs):
            self.dp_ep_narrow = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, names):
            return tuple(torch.zeros((1, 1), dtype=torch.bfloat16) for _ in names)

        def load_padded_tensor(self, name, *, rows):
            return torch.zeros((1, 1), dtype=torch.bfloat16)

        def load_tensor(self, name, *args, **kwargs):
            if name.startswith(("vision.", "aligner.", "image_")):
                loaded_vision_names.append(name)
            return torch.zeros(1, dtype=torch.bfloat16)

    monkeypatch.setattr(ds_weights, "ModelConfig", SimpleNamespace(load=lambda *a, **k: SimpleNamespace(
        vision={"hidden_size": 1152},
        layers=0,
        text={"num_hidden_layers": 0, "hidden_size": 5120, "vocab_size": 129280},
        draft=None,
        quantization=None,
    )))
    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", DummyLoader)
    dummy_manifest = SimpleNamespace(metadata_path="unused")

    from hyperflare_recipes.components.parallel import TensorParallelShard

    shard = TensorParallelShard(0, 1)
    loaded_lm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=True,
    )
    assert loaded_lm.vision is None
    assert loaded_vision_names == []

    loaded_vlm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=False,
    )
    assert loaded_vlm.vision is not None
    assert sorted(loaded_vision_names) == ["aligner.proj.weight", "image_start", "vision.encoder.weight"]


def test_exported_speculative_widths_for_split_speculative_drafts():
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, SpeculationParameters

    base = DeepSeek41Parameters(
        max_concurrency=64,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            packed_verification=True,
            draft_prefix_selection="gpu",
        ),
    )
    # Default fused packed schedule exports full integer range (1..=8).
    assert PreparationConfig(parameters=base, devices=(0, 1, 2, 3)).exported_speculative_widths == (1, 2, 3, 4, 5, 6, 7, 8)

    # --speculative-schedule split --split-speculative-drafts 5 trims exported widths to (1..=6)
    # so Helios/Ember accept width-6 split graphs and reserve exact 6-token KV headroom.
    split5 = PreparationConfig(
        parameters=replace(base, speculative_schedule="split", split_speculative_drafts=5),
        devices=(0, 1, 2, 3),
    )
    assert split5.exported_speculative_widths == (1, 2, 3, 4, 5, 6)

    # --speculative-schedule both --split-speculative-drafts 5 exports (1..=8), covering both 6 and 8.
    both5 = PreparationConfig(
        parameters=replace(base, speculative_schedule="both", split_speculative_drafts=5),
        devices=(0, 1, 2, 3),
    )
    assert both5.exported_speculative_widths == (1, 2, 3, 4, 5, 6, 7, 8)

    # --speculative-schedule split --split-speculative-drafts 3 trims exported widths to (1..=4).
    split3 = PreparationConfig(
        parameters=replace(base, speculative_schedule="split", split_speculative_drafts=3),
        devices=(0, 1, 2, 3),
    )
    assert split3.exported_speculative_widths == (1, 2, 3, 4)

    # Verify non-packed (geometric) speculative_widths also inject split_width cleanly.
    fake_geom = SimpleNamespace(
        speculative_widths=(1, 2, 4, 8),
        dspark=True,
        split_speculative_drafts=5,
        speculative_schedule="split",
    )
    assert PreparationConfig.exported_speculative_widths.fget(fake_geom) == (1, 2, 4, 6)
    fake_geom.speculative_schedule = "both"
    assert PreparationConfig.exported_speculative_widths.fget(fake_geom) == (1, 2, 4, 6, 8)

    # #160 rev=8482 Note 1: exported_speculative_token_capacity actually shrinks to match
    # the trimmed split width (both at C1 with default capacity=None and at C1024 with explicit 2048).
    c1_split5 = PreparationConfig(
        parameters=replace(
            base,
            max_concurrency=1,
            speculative_schedule="split",
            split_speculative_drafts=5,
            speculation=SpeculationParameters(
                draft_tokens=7,
                max_draft_tokens=7,
                packed_verification=True,
                token_capacity=None,
                draft_prefix_selection="gpu",
            ),
        ),
        devices=(0, 1, 2, 3),
    )
    assert c1_split5.exported_speculative_widths == (1, 2, 3, 4, 5, 6)
    assert c1_split5.exported_speculative_token_capacity == 6

    c1024_base = DeepSeek41Parameters(
        max_concurrency=256,
        speculative_schedule="split",
        split_speculative_drafts=5,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            packed_verification=True,
            token_capacity=2048,
            draft_prefix_selection="gpu",
        ),
    )
    c1024_split5 = PreparationConfig(parameters=c1024_base, devices=(0, 1, 2, 3))
    assert c1024_split5.exported_speculative_token_capacity == 1536  # 256 * 6 < 2048

    # Tighter explicit --speculative-token-capacity is preserved.
    c1024_tight = PreparationConfig(
        parameters=replace(
            c1024_base,
            speculation=replace(c1024_base.speculation, token_capacity=1024),
        ),
        devices=(0, 1, 2, 3),
    )
    assert c1024_tight.exported_speculative_token_capacity == 1024

    # Both/fused schedules preserve full 2048 capacity for width-8 graphs.
    c1024_both = PreparationConfig(
        parameters=replace(c1024_base, speculative_schedule="both"),
        devices=(0, 1, 2, 3),
    )
    assert c1024_both.exported_speculative_token_capacity == 2048

    # #161 rev=8497 Note 6: packed_speculative_depth_shapes (used by --speculative-reference-graphs)
    # stays strictly within exported_speculative_widths and exported_speculative_token_capacity.
    for cfg_base in (c1_split5, c1024_split5, c1024_tight, c1024_both):
        cfg = PreparationConfig(
            parameters=replace(
                cfg_base.parameters,
                speculation=replace(cfg_base.parameters.speculation, graph_budget=128),
            ),
            devices=cfg_base.devices,
        )
        shapes = cfg.packed_speculative_depth_shapes
        assert shapes, "expected non-empty packed_speculative_depth_shapes"
        assert all(w in cfg.exported_speculative_widths for _, w, _ in shapes)
        assert max(t for _, _, t in shapes) <= cfg.exported_speculative_token_capacity
    c1024_split5_ref = PreparationConfig(
        parameters=replace(
            c1024_split5.parameters,
            speculation=replace(c1024_split5.parameters.speculation, graph_budget=128),
        ),
        devices=(0, 1, 2, 3),
    )
    c1024_both_ref = PreparationConfig(
        parameters=replace(
            c1024_both.parameters,
            speculation=replace(c1024_both.parameters.speculation, graph_budget=128),
        ),
        devices=(0, 1, 2, 3),
    )
    assert max(w for _, w, _ in c1024_split5_ref.packed_speculative_depth_shapes) == 6
    assert max(t for _, _, t in c1024_split5_ref.packed_speculative_depth_shapes) == 1536
    assert max(w for _, w, _ in c1024_both_ref.packed_speculative_depth_shapes) == 8
    assert max(t for _, _, t in c1024_both_ref.packed_speculative_depth_shapes) == 2048
