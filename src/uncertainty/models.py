"""Shared local-model loading for all model-backed scripts.

Every model-backed script goes through this module, so the model location
comes from one place: the ``model_dir`` argument or the
``UNCERTAINTY_MODEL_DIR`` environment variable (see :mod:`uncertainty.config`).
Heavy imports (``torch``/``transformers``) happen only when a loader is called.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_tokenizer(model_dir: str | os.PathLike | None = None) -> Any:
    """Load the local tokenizer (offline)."""
    from transformers import AutoTokenizer

    from .config import resolve_model_dir

    path = resolve_model_dir(model_dir)
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def model_loading_options_from_generation(
    generation_data: dict[str, Any],
) -> dict[str, Any]:
    """Read the recorded model-loading settings, falling back for legacy runs."""
    metadata = generation_data.get("metadata", {})
    config = metadata.get("config", {}) if isinstance(metadata, dict) else {}
    model_config = config.get("model", {}) if isinstance(config, dict) else {}
    if not isinstance(model_config, dict):
        model_config = {}
    return {
        "quantization": model_config.get("quantization", "4bit_nf4_double"),
        "compute_dtype": model_config.get("compute_dtype", "float16"),
        "device_map": model_config.get("device_map", "auto"),
        "revision": model_config.get("revision"),
    }


def model_loading_metadata(model: Any) -> dict[str, Any]:
    """Return the effective model-loading settings recorded by the shared loader."""
    metadata = getattr(model, "_uncertainty_load_metadata", None)
    if not isinstance(metadata, dict):
        raise ValueError("Model was not loaded through uncertainty.models")
    return dict(metadata)


def model_loading_identity(model: Any) -> dict[str, str]:
    """Return model-loading settings that affect computation, not placement."""
    metadata = model_loading_metadata(model)
    return {
        "quantization": metadata["quantization"],
        "compute_dtype": metadata["compute_dtype"],
    }


def load_causal_lm(
    model_dir: str | os.PathLike | None = None,
    device_map: str | dict[str, Any] = "auto",
    revision: str | None = None,
    quantization: str = "4bit_nf4_double",
    compute_dtype: str = "float16",
) -> tuple[Any, Any, Path]:
    """Load a local causal LM with the requested quantization and compute dtype.

    Returns ``(tokenizer, model, resolved_model_dir)``; the model is in eval
    mode. Quantized modes require a CUDA-capable PyTorch/bitsandbytes
    installation.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .config import resolve_model_dir

    path = resolve_model_dir(model_dir)
    dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if compute_dtype not in dtypes:
        raise ValueError(f"Unsupported compute dtype: {compute_dtype}")
    if quantization not in {"none", "8bit", "4bit", "4bit_nf4_double"}:
        raise ValueError(f"Unsupported quantization mode: {quantization}")
    torch_dtype = dtypes[compute_dtype]

    load_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "torch_dtype": torch_dtype,
        "local_files_only": True,
        "revision": revision,
    }
    if quantization != "none":
        from transformers import BitsAndBytesConfig

        if quantization == "8bit":
            quant_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=(
                    quantization == "4bit_nf4_double"
                ),
            )
        load_kwargs["quantization_config"] = quant_config

    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, revision=revision
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        **load_kwargs,
    )
    model.eval()
    actual_device_map = getattr(model, "hf_device_map", device_map)
    if isinstance(actual_device_map, dict):
        actual_device_map = {
            str(key): str(value) for key, value in actual_device_map.items()
        }
    else:
        actual_device_map = str(actual_device_map)
    model._uncertainty_load_metadata = {
        "quantization": quantization,
        "compute_dtype": compute_dtype,
        "device_map": actual_device_map,
    }
    return tokenizer, model, path


def load_quantized_causal_lm(
    model_dir: str | os.PathLike | None = None,
    device_map: str | dict[str, Any] = "auto",
    revision: str | None = None,
    quantization: str = "4bit_nf4_double",
    compute_dtype: str = "float16",
) -> tuple[Any, Any, Path]:
    """Backward-compatible name for :func:`load_causal_lm`."""
    return load_causal_lm(
        model_dir,
        device_map=device_map,
        revision=revision,
        quantization=quantization,
        compute_dtype=compute_dtype,
    )
