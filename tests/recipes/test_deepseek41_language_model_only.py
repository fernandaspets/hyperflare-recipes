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
            pass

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

    loaded_vlm = ds_weights.ModelWeights.load(
        dummy_manifest, torch.device("cpu"), shard=shard, dspark=False, language_model_only=False,
    )
    assert loaded_vlm.vision is not None
    assert sorted(loaded_vision_names) == ["aligner.proj.weight", "image_start", "vision.encoder.weight"]
