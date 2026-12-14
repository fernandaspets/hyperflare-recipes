# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 --language-model-only separable vision."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


def test_language_model_only_parameter_validation_and_weights_skip(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _default_parameters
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

    loaded_vision_names = []
    loader_kwargs_seen = []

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
            loader_kwargs_seen.append(dict(kwargs))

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

    monkeypatch.setattr(
        ds_weights,
        "ModelConfig",
        SimpleNamespace(
            load=lambda *a, **k: SimpleNamespace(
                vision={"hidden_size": 1152},
                layers=0,
                text={"num_hidden_layers": 0, "hidden_size": 5120, "vocab_size": 129280},
                draft=None,
                quantization=None,
            )
        ),
    )
    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", DummyLoader)
    dummy_manifest = SimpleNamespace(metadata_path="unused")
    shard = TensorParallelShard(0, 1)

    loaded_lm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=True,
    )
    assert loaded_lm.vision is None
    assert loaded_vision_names == []
    assert loader_kwargs_seen[-1]["language_model_only"] is True

    loaded_vlm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=False,
    )
    assert loaded_vlm.vision is not None
    assert sorted(loaded_vision_names) == ["aligner.proj.weight", "image_start", "vision.encoder.weight"]
    assert loader_kwargs_seen[-1]["language_model_only"] is False


def test_deepseek_weight_loader_skips_vision_and_bias_vl_selection():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights

    all_names = {
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.gate.weight",
        "layers.0.ffn.gate.bias",
        "layers.0.ffn.gate.bias_vl",
        "vision.encoder.weight",
        "aligner.proj.weight",
        "image_start",
    }

    def make_loader(language_model_only: bool):
        loader = object.__new__(ds_weights.DeepSeekWeightLoader)
        loader.dspark = False
        loader.language_model_only = language_model_only
        loader.trellismx_source = None
        loader.manifest = SimpleNamespace(tensors=all_names)
        loader.prefixes = None
        loader.shard = TensorParallelShard(0, 1)
        loader.device = torch.device("cpu")
        return loader

    lm_selected = make_loader(True)._selected_names()
    assert "vision.encoder.weight" not in lm_selected
    assert "aligner.proj.weight" not in lm_selected
    assert "image_start" not in lm_selected
    assert "layers.0.ffn.gate.bias_vl" not in lm_selected
    assert "layers.0.ffn.gate.bias" in lm_selected

    vlm_selected = make_loader(False)._selected_names()
    assert {"vision.encoder.weight", "aligner.proj.weight", "image_start", "layers.0.ffn.gate.bias_vl"} <= vlm_selected


def test_deepseek_weight_loader_load_layer_omits_image_bias_in_lm_only():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as ds_weights

    def run_load_layer(language_model_only: bool):
        loaded_tensors = []
        loader = object.__new__(ds_weights.DeepSeekWeightLoader)
        loader.dspark = False
        loader.language_model_only = language_model_only
        loader.trellismx_source = None
        loader.tiered_packer = None
        loader.share_expert_slabs = False
        loader.expert_scale_compression = None
        loader.lcm_shards = None
        loader.engram_full_projection = False
        loader.shard = TensorParallelShard(0, 1)
        loader.device = torch.device("cpu")
        loader.config = SimpleNamespace(
            vision={"hidden_size": 1152},
            text={
                "num_attention_heads": 64,
                "head_dim": 512,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "moe_intermediate_size": 2048,
                "n_routed_experts": 2,
                "engram_layer_ids": (),
                "first_k_dense_replace": 0,
                "yoco_layer_ids": (),
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
                "index_layer_ids": (),
                "compressed_layer_ids": (),
                "candidate_source_layer_id": 99,
            },
            has_index=lambda _i: False,
            compression_ratio=lambda _i: 0,
            shared_kv_source=lambda _i: None,
        )
        loader._sources = {}
        loader.load_linear_group = lambda *a, **kw: torch.zeros((1, 1))
        loader.load_attention_output = lambda *a, **kw: torch.zeros((1, 1))
        loader.load_padded_tensor = lambda *a, **kw: torch.zeros((1,))
        loader.load_experts = lambda *a, **kw: torch.zeros((1,))
        loader.load_linear = lambda *a, **kw: torch.zeros((1, 1))

        def record_tensor(name, *args, **kwargs):
            loaded_tensors.append(name)
            return torch.zeros((1,))

        loader.load_tensor = record_tensor
        layer = loader.load_layer(0)
        return layer, loaded_tensors

    lm_layer, lm_names = run_load_layer(True)
    assert lm_layer.experts.vision_correction is None
    assert "layers.0.ffn.gate.bias_vl" not in lm_names

    vlm_layer, vlm_names = run_load_layer(False)
    assert vlm_layer.experts.vision_correction is not None
    assert "layers.0.ffn.gate.bias_vl" in vlm_names


def test_language_model_only_rejected_fail_closed_on_sm103(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, VisionParameters
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    lm_only = replace(
        RECIPE.parameters,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
        expert_scale_compression=replace(RECIPE.parameters.expert_scale_compression, encoding=None),
    )
    sm103_ctx = ParameterContext(
        world_size=1,
        recipe=RECIPE,
        gpus=(SimpleNamespace(capability=(10, 3), memory_bytes=200 << 30, name="SM103"),),
    )
    with pytest.raises(UsageError, match="SM103.*--language-model-only"):
        lm_only.validate(sm103_ctx)

    sm103_cfg = object.__new__(SM103Config)
    with pytest.raises(ValueError, match="SM103.*--language-model-only"):
        ds_bootstrap.PreparationConfig(
            parameters=lm_only,
            devices=(0,),
            sm103=sm103_cfg,
            kernel_cache="/tmp/unused",
        )

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 3))
    with pytest.raises(ValueError, match="SM103.*--language-model-only"):
        ds_bootstrap._prepare_reference_rank(
            SimpleNamespace(),
            SimpleNamespace(devices=(0,), language_model_only=True),
            rank=0,
            group=None,
            core_storage=None,
        )


def test_declare_weights_omits_vision_component_when_none():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.bootstrap import declare_weights
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights

    weights = ModelWeights(
        config=SimpleNamespace(),
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((2, 2), dtype=torch.bfloat16),
        norm=torch.zeros((2,), dtype=torch.bfloat16),
        head=torch.zeros((2, 2), dtype=torch.bfloat16),
        layers=(),
        draft=None,
        allocated_bytes=0,
        vision=None,
    )
    weight_components = ("embedding", "norm", "head", *(() if weights.vision is None else ("vision",)), "draft")
    assert "vision" not in weight_components
    declared = declare_weights(weights, components=weight_components)
    assert declared is not None
