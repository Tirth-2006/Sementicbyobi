import sys
from types import ModuleType, SimpleNamespace

import pytest

from uncertainty.models import (
    load_causal_lm,
    model_loading_identity,
    model_loading_metadata,
    model_loading_options_from_generation,
)


@pytest.mark.parametrize(
    ("quantization", "expected_quantization"),
    [
        ("none", None),
        ("8bit", {"load_in_8bit": True}),
        (
            "4bit_nf4_double",
            {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_use_double_quant": True,
            },
        ),
    ],
)
def test_loader_passes_requested_dtype_and_quantization(
    tmp_path, monkeypatch, quantization, expected_quantization
):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    calls = {}

    class FakeModel:
        config = SimpleNamespace(_commit_hash="model-revision")
        hf_device_map = {"model": 0}

        def eval(self):
            calls["eval"] = True

    fake_model = FakeModel()

    class FakeTokenizerLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return "tokenizer"

    class FakeModelLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls["model_kwargs"] = kwargs
            return fake_model

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            calls["bnb_kwargs"] = kwargs

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = FakeTokenizerLoader
    transformers.AutoModelForCausalLM = FakeModelLoader
    transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
    torch = SimpleNamespace(
        float16="float16", bfloat16="bfloat16", float32="float32"
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)

    tokenizer, model, resolved = load_causal_lm(
        model_dir,
        quantization=quantization,
        compute_dtype="bfloat16",
    )

    assert tokenizer == "tokenizer"
    assert model is fake_model
    assert resolved == model_dir
    assert calls["eval"] is True
    kwargs = calls["model_kwargs"]
    assert kwargs["torch_dtype"] == "bfloat16"
    assert kwargs["device_map"] == "auto"
    if expected_quantization is None:
        assert "quantization_config" not in kwargs
    else:
        assert calls["bnb_kwargs"] == expected_quantization
        assert kwargs["quantization_config"] is not None
    assert model_loading_metadata(model) == {
        "quantization": quantization,
        "compute_dtype": "bfloat16",
        "device_map": {"model": "0"},
    }
    assert model_loading_identity(model) == {
        "quantization": quantization,
        "compute_dtype": "bfloat16",
    }


def test_generation_loading_options_reuse_recorded_configuration():
    options = model_loading_options_from_generation(
        {
            "metadata": {
                "config": {
                    "model": {
                        "quantization": "none",
                        "compute_dtype": "bfloat16",
                        "device_map": "auto",
                        "revision": "abc123",
                    }
                }
            }
        }
    )
    assert options == {
        "quantization": "none",
        "compute_dtype": "bfloat16",
        "device_map": "auto",
        "revision": "abc123",
    }


def test_generation_loading_options_support_legacy_metadata():
    assert model_loading_options_from_generation({}) == {
        "quantization": "4bit_nf4_double",
        "compute_dtype": "float16",
        "device_map": "auto",
        "revision": None,
    }
