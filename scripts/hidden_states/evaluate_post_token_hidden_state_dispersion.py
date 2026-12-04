"""Extract and evaluate post-token hidden-state dispersion."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.hidden_states import extract_hidden_state_features as original
from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config, resolve_model_dir
from uncertainty.hidden_states.checkpoint import (
    QuestionCheckpoint,
    mean_rows,
    open_memmap,
)
from uncertainty.models import (
    model_loading_identity,
    model_loading_metadata,
    model_loading_options_from_generation,
)
from uncertainty.utils.provenance import sha256_file


def resolve_relative_hidden_state_depth(
    layer_count: int, depth: str
) -> tuple[int, str]:
    """Resolve a percent depth or ``last`` to a returned hidden-state index."""
    if type(layer_count) is not int or layer_count < 1:
        raise ValueError("layer_count must be a positive integer")
    normalized = depth.strip().lower()
    if normalized == "last":
        return layer_count, "last"
    if normalized.endswith("%"):
        try:
            fraction = float(normalized[:-1]) / 100
        except ValueError as error:
            raise ValueError(f"Invalid relative hidden-state depth: {depth}") from error
        label = f"{fraction * 100:g}pct"
    else:
        try:
            fraction = float(normalized)
        except ValueError as error:
            raise ValueError(f"Invalid relative hidden-state depth: {depth}") from error
        label = f"{fraction * 100:g}pct"
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Relative hidden-state depth must be between 0% and 100%")
    return math.floor(fraction * layer_count + 0.5), label


def extract_post_token_vector(
    model: original.CausalModelProtocol,
    tokenizer: original.TokenizerProtocol,
    prompt: str,
    answer: str,
    hidden_state_index: int = -1,
) -> tuple[np.ndarray, list[int], int]:
    encoded = tokenizer(
        prompt + answer,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"][0]
    offsets = encoded["offset_mapping"][0].tolist()
    positions = original.answer_positions(
        offsets, len(prompt), len(answer), input_ids.tolist()
    )
    device = next(model.parameters()).device
    model_inputs = {
        "input_ids": input_ids.unsqueeze(0).to(device),
        "attention_mask": torch.ones_like(input_ids).unsqueeze(0).to(device),
    }
    with torch.inference_mode():
        output = model(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
        )
    hidden_states = output.hidden_states
    if not isinstance(hidden_states, tuple) or not hidden_states:
        raise ValueError("Model did not return hidden states")
    try:
        selected = hidden_states[hidden_state_index][0, positions, :].float()
    except IndexError as error:
        raise ValueError(
            f"Model does not return hidden state index {hidden_state_index}"
        ) from error
    vector = selected.mean(dim=0).cpu().numpy().astype(np.float32, copy=False)
    del output, hidden_states, model_inputs, selected
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"Unexpected vector shape: {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("Post-token vector contains non-finite values")
    return vector, positions, int(input_ids.numel())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-file", type=Path, required=True)
    parser.add_argument("--correctness-file", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--hidden-state-index", type=int)
    parser.add_argument(
        "--hidden-state-depth",
        help="Relative transformer depth (e.g. 50%%, 75%%, or last)",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        experiment_config = load_yaml_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    hidden_state_config = experiment_config.get("hidden_states", {})
    if not isinstance(hidden_state_config, dict):
        parser.error("Configuration section 'hidden_states' must be an object")
    configured_hidden_state_index = hidden_state_config.get("index", -1)
    if type(configured_hidden_state_index) is not int:
        parser.error("Configured hidden-state index must be an integer")
    requested_hidden_state_index = (
        args.hidden_state_index
        if args.hidden_state_index is not None
        else configured_hidden_state_index
    )
    if args.hidden_state_depth is not None and args.hidden_state_index is not None:
        parser.error(
            "--hidden-state-depth and --hidden-state-index are mutually exclusive"
        )
    correctness_path = args.correctness_file or args.generation_file.with_name(
        f"{args.generation_file.stem}_low_temp_correctness.json"
    )
    base_output_dir = args.output_dir or args.generation_file.parent / "hidden_states"

    generation_data = original.load_json(args.generation_file)
    question_ids, generations, few_shot_prompt = original.load_generation_questions(
        generation_data
    )
    correctness = original.load_correctness(correctness_path, question_ids)
    response_counts = [
        len(generations[qid]["high_temp_generations"]["responses"])
        for qid in question_ids
    ]
    answer_count = sum(response_counts)
    offsets = np.cumsum([0, *response_counts])
    model_dir = resolve_model_dir(args.model_dir)
    model_name = args.model_name or model_dir.name
    if (
        not model_name
        or model_name in {".", ".."}
        or Path(model_name).name != model_name
    ):
        raise ValueError("--model-name must be a non-empty name, not a path")
    loading_options = model_loading_options_from_generation(generation_data)
    tokenizer, model = original.load_model(model_dir, **loading_options)
    loading_metadata = model_loading_metadata(model)
    config = model.config
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(config, "n_embd", None)
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("Model config must define hidden size")
    layer_count = getattr(config, "num_hidden_layers", None)
    if layer_count is None:
        layer_count = getattr(config, "n_layer", None)
    if type(layer_count) is not int or layer_count < 1:
        raise ValueError("Model config must define layer count")
    hidden_states = layer_count + 1
    relative_depth_label = None
    relative_depth = None
    if args.hidden_state_depth is not None:
        actual_hidden_state_index, relative_depth_label = (
            resolve_relative_hidden_state_depth(
                layer_count, args.hidden_state_depth
            )
        )
        relative_depth = (
            "last"
            if relative_depth_label == "last"
            else float(relative_depth_label.removesuffix("pct")) / 100
        )
    else:
        actual_hidden_state_index = (
            requested_hidden_state_index
            if requested_hidden_state_index >= 0
            else hidden_states + requested_hidden_state_index
        )
    if actual_hidden_state_index < 0 or actual_hidden_state_index >= hidden_states:
        raise ValueError(
            f"Hidden-state index {requested_hidden_state_index} is invalid for "
            f"{hidden_states} returned states"
        )
    output_name = (
        f"post_token_depth_{relative_depth_label}"
        if relative_depth_label is not None
        else "post_token"
    )
    output_dir = base_output_dir / model_name / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "generation_file_sha256": sha256_file(args.generation_file),
        "correctness_file_sha256": sha256_file(correctness_path),
        "model_name": model_name,
        "model_revision": getattr(config, "_commit_hash", None),
        "model_loading": model_loading_identity(model),
        "hidden_state_index": actual_hidden_state_index,
        "hidden_state_relative_depth": relative_depth,
        "hidden_size": hidden_size,
        "answer_counts": response_counts,
    }
    checkpoint = QuestionCheckpoint(
        output_dir / "checkpoint.json", question_ids, run_config, args.resume
    )
    feature_path = output_dir / "answer_features.npy"
    question_feature_path = output_dir / "question_features.npy"
    dispersion_path = output_dir / "question_dispersion.npy"
    answer_indices_path = output_dir / "answer_indices.npy"
    answer_counts_path = output_dir / "answer_counts.npy"
    ids_path = output_dir / "question_ids.npy"
    labels_path = output_dir / "question_correct.npy"
    array_paths = (
        feature_path,
        question_feature_path,
        dispersion_path,
        answer_indices_path,
        answer_counts_path,
        ids_path,
        labels_path,
    )
    if not checkpoint.resuming_existing_state and not args.resume:
        existing = [str(path) for path in array_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Output arrays already exist; pass --resume or choose another "
                f"--output-dir: {existing}"
            )
    answer_features = open_memmap(
        feature_path,
        (answer_count, hidden_size),
        np.float32,
        checkpoint.resuming_existing_state,
    )
    question_features = open_memmap(
        question_feature_path,
        (len(question_ids), hidden_size),
        np.float32,
        checkpoint.resuming_existing_state,
    )
    dispersions = open_memmap(
        dispersion_path,
        (len(question_ids),),
        np.float32,
        checkpoint.resuming_existing_state,
    )
    answer_indices = open_memmap(
        answer_indices_path,
        (answer_count,),
        np.int32,
        checkpoint.resuming_existing_state,
    )
    if not checkpoint.resuming_existing_state:
        np.save(ids_path, np.asarray(question_ids, dtype=f"<U{max(map(len, question_ids))}"))
        np.save(labels_path, np.asarray([correctness[qid] for qid in question_ids], dtype=np.int8))
        np.save(answer_counts_path, np.asarray(response_counts, dtype=np.int64))
    else:
        if (
            not ids_path.exists()
            or not labels_path.exists()
            or not answer_counts_path.exists()
        ):
            raise FileNotFoundError(
                "Question ID, label, or answer-count sidecar is missing"
            )
        if (
            np.load(ids_path, allow_pickle=False).astype(str).tolist()
            != question_ids
        ):
            raise ValueError("Saved question IDs do not match current inputs")
        if not np.array_equal(
            np.load(labels_path, allow_pickle=False),
            [correctness[qid] for qid in question_ids],
        ):
            raise ValueError("Saved correctness labels do not match current inputs")
        if not np.array_equal(
            np.load(answer_counts_path, allow_pickle=False), response_counts
        ):
            raise ValueError("Saved answer counts do not match current inputs")

    details_dir = output_dir / "question_details"
    details_dir.mkdir(exist_ok=True)
    for question_index, question_id in enumerate(question_ids):
        if checkpoint.is_completed(question_index):
            continue
        start, stop = int(offsets[question_index]), int(offsets[question_index + 1])
        entry = generations[question_id]
        responses = entry["high_temp_generations"]["responses"]
        prompt = original.build_prompt(
            few_shot_prompt, entry["question"]
        )
        details_path = details_dir / f"{question_index:08d}.jsonl"
        temporary_path = details_path.with_name(details_path.name + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as details_file:
                for answer_index, response in enumerate(responses):
                    vector, positions, input_token_count = extract_post_token_vector(
                        model,
                        tokenizer,
                        prompt,
                        response["response"],
                        actual_hidden_state_index,
                    )
                    if vector.shape != (hidden_size,):
                        raise ValueError(f"Unexpected vector shape for {question_id}")
                    answer_features[start + answer_index] = vector
                    answer_indices[start + answer_index] = answer_index
                    details_file.write(
                        json.dumps(
                            {
                                "answer_index": answer_index,
                                "answer_token_positions": positions,
                                "input_token_count": input_token_count,
                            }
                        )
                        + "\n"
                    )
        question_features[question_index] = mean_rows(
            answer_features, start, stop
        )
        distance_sum = 0.0
        for offset in range(start, stop, 64):
            vectors = np.asarray(
                answer_features[offset : min(offset + 64, stop)],
                dtype=np.float64,
            )
            distances = np.linalg.norm(
                vectors - question_features[question_index], axis=1
            )
            distance_sum += float(distances.sum(dtype=np.float64))
        dispersion = distance_sum / (stop - start)
        if not np.isfinite(dispersion) or dispersion < 0:
            raise ValueError(f"Invalid dispersion for {question_id}")
        dispersions[question_index] = dispersion
        for array in (
            answer_features,
            question_features,
            dispersions,
            answer_indices,
        ):
            array.flush()
        temporary_path.replace(details_path)
        checkpoint.mark_completed(question_index)
        print(
            f"Completed question {question_index + 1}/{len(question_ids)}: "
            f"{question_id}"
        )

    values = np.asarray(dispersions, dtype=np.float32)
    metadata = {
        "source_script": "evaluate_post_token_hidden_state_dispersion.py",
        "input_file": str(args.generation_file),
        "model": model_name,
        "model_path": str(model_dir),
        "model_revision": getattr(config, "_commit_hash", None),
        **loading_metadata,
        "hidden_state_index": actual_hidden_state_index,
        "hidden_state_relative_depth": relative_depth,
        "hidden_size": hidden_size,
        "position_alignment": "hidden state at selected answer token position p",
        "pooling": "mean over selected answer-token hidden states",
        "question_indexing": "lexicographically sorted question IDs",
        "num_questions": len(question_ids),
        "num_answers": answer_count,
        "answer_feature_shape": list(answer_features.shape),
        "question_feature_shape": list(question_features.shape),
        "answer_feature_dtype": str(answer_features.dtype),
        "question_feature_dtype": str(question_features.dtype),
        "validation_failures": 0,
        "resume_checkpoint": str(output_dir / "checkpoint.json"),
        "dispersion": {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean(dtype=np.float32)),
            "median": float(np.median(values)),
            "std": float(values.std(dtype=np.float32)),
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved answer features to {feature_path}")
    print(f"Saved question features to {question_feature_path}")
    print(f"Saved extraction metadata to {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
