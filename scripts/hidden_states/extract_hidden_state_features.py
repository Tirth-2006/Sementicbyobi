"""Extract causal hidden-state features for saved high-temperature answers."""
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from uncertainty.hidden_states.extraction import (
    POOLING_STRATEGIES,
    CausalModelProtocol,
    TokenizerProtocol,
    answer_positions,  # noqa: F401  (re-exported for sibling scripts)
    build_prompt,
    extract_record,
    pool_hidden_states,  # noqa: F401  (re-exported for sibling scripts)
)
from uncertainty.config import resolve_model_dir
from uncertainty.hidden_states.checkpoint import (
    QuestionCheckpoint,
    mean_rows,
    open_memmap,
)
from uncertainty.models import (
    load_causal_lm,
    model_loading_identity,
    model_loading_metadata,
    model_loading_options_from_generation,
)
from uncertainty.utils.provenance import collect_environment, sha256_file


def load_model(
    model_dir: str | Path | None = None,
    **loading_options: Any,
) -> tuple[TokenizerProtocol, CausalModelProtocol]:
    """Load a model from a CLI path or ``UNCERTAINTY_MODEL_DIR``."""
    tokenizer, model, _ = load_causal_lm(model_dir, **loading_options)
    return tokenizer, model


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_generation_questions(
    generation_data: dict[str, Any],
) -> tuple[list[str], dict[str, dict[str, Any]], str]:
    generations = generation_data.get("generations")
    metadata = generation_data.get("metadata")
    if not isinstance(generations, dict) or not generations:
        raise ValueError("Generation file must contain at least one question")
    if not isinstance(metadata, dict) or not isinstance(
        metadata.get("few_shot_prompt"), str
    ):
        raise ValueError("Generation metadata must contain few_shot_prompt")

    question_ids = sorted(generations)
    if not all(isinstance(question_id, str) for question_id in question_ids):
        raise ValueError("Generation question IDs must be strings")
    for question_id in question_ids:
        entry = generations[question_id]
        high_temp = entry.get("high_temp_generations") if isinstance(entry, dict) else None
        responses = high_temp.get("responses") if isinstance(high_temp, dict) else None
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("question"), str)
            or not isinstance(responses, list)
            or not responses
            or any(
                not isinstance(response, dict)
                or not isinstance(response.get("response"), str)
                for response in responses
            )
        ):
            raise ValueError(f"Invalid generation entry for {question_id}")
    return question_ids, generations, metadata["few_shot_prompt"]


def load_correctness(
    path: Path, question_ids: list[str] | None = None
) -> dict[str, int]:
    data = load_json(path)
    questions = data.get("questions")
    if not isinstance(questions, list):
        raise ValueError("Correctness file must contain a question list")
    result: dict[str, int] = {}
    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("Invalid correctness record")
        question_id = item.get("question_id")
        correct = item.get("correct")
        if (
            not isinstance(question_id, str)
            or question_id in result
            or type(correct) is not int
            or correct not in (0, 1)
        ):
            raise ValueError("Invalid correctness record")
        result[question_id] = correct
    if question_ids is not None and set(result) != set(question_ids):
        raise ValueError("Generation and correctness question IDs do not match")
    return result


def write_report(
    metadata: dict[str, Any], analysis: dict[str, Any], path: Path
) -> None:
    report = [
        "# Phase 3 Experiment 3: Hidden-State Feature Extraction",
        "",
        "## Objective",
        "",
        "This experiment extracts internal hidden-state representations from "
        "the saved high-temperature answers. The representations are "
        "features for a future question-level cross-validated probe; they are not "
        "treated as uncertainty scores and no predictive probe is trained here.",
        "",
        "## Methodology",
        "",
        "- Prompts were reconstructed with the existing raw few-shot prompt plus "
        "`Question: ...\\nAnswer:` format.",
        "- Saved answers were teacher-forced as `prompt + answer`; responses were "
        "not regenerated.",
        "- Answer tokens were selected using the existing character-offset overlap "
        "rule, including boundary-crossing tokens.",
        "- For answer token position `p`, the representation was taken from the "
        "causal predictor position `p-1`.",
        "- Four pooling strategies were saved for every returned hidden-state "
        "index: "
        "first, last, mean, and max over causal answer-token predictor states.",
        "- Question-level features are the unweighted mean of the answer-level "
        "feature vectors for each question. This preserves the existing question "
        "unit and avoids treating repeated responses as independent correctness "
        "examples.",
        "",
        "## Implementation",
        "",
        f"- Model: {metadata['model']}",
        f"- Quantization: {metadata['quantization']}",
        f"- Compute dtype: {metadata['compute_dtype']}",
        f"- Device map: {metadata['device_map']}",
        f"- Hidden-state indices returned: {metadata['num_hidden_state_indices']}",
        f"- Hidden-state index convention: {metadata['layer_index_convention']}",
        f"- Hidden dimension: {metadata['hidden_size']}",
        f"- Inference batch size: {metadata['batch_size']}",
        "- Hidden states were converted to float32 and written directly to "
        "disk-backed memory maps to avoid float16 overflow.",
        f"- Completed questions: {metadata['num_questions']}",
        "",
        "## Descriptive observations",
        "",
        f"- Per-answer feature tensor shape: `{metadata['answer_feature_shape']}`.",
        f"- Question aggregate tensor shape: `{metadata['question_feature_shape']}`.",
        f"- Maximum mean feature norm: {analysis['maximum_mean_feature_norm']:.6f}.",
        f"- Minimum finite feature norm: {analysis['minimum_mean_feature_norm']:.6f}.",
        "",
        "These summaries characterize representation scale only. They do not "
        "measure correctness prediction and should not be interpreted as probe "
        "performance.",
        "",
        "## Limitations and next experiment",
        "",
        "Boundary-crossing tokens are retained for consistency with previous "
        "teacher-forced extraction and therefore are not exact character-level "
        "answer-only states. The selected quantization and compute dtype are "
        "recorded from the model loader. The next experiment should evaluate "
        "layer-wise probes using question-level cross-validation, with all answer "
        "representations grouped within each question split.",
    ]
    path.write_text("\n".join(report) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-file", type=Path, required=True)
    parser.add_argument("--correctness-file", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    correctness_path = args.correctness_file or args.generation_file.with_name(
        f"{args.generation_file.stem}_low_temp_correctness.json"
    )
    base_output_dir = args.output_dir or args.generation_file.parent / "hidden_states"
    if args.batch_size != 1:
        raise ValueError(
            "Only batch size 1 is supported because variable answer token spans "
            "require per-answer offset handling and memory-limited extraction."
        )

    generation_data = load_json(args.generation_file)
    question_ids, generations, few_shot_prompt = load_generation_questions(
        generation_data
    )
    correctness = load_correctness(correctness_path, question_ids)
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
    output_dir = base_output_dir / model_name / "predictor"
    output_dir.mkdir(parents=True, exist_ok=True)
    loading_options = model_loading_options_from_generation(generation_data)
    tokenizer, model = load_model(model_dir, **loading_options)
    model_config = model.config
    loading_metadata = model_loading_metadata(model)
    model_revision = getattr(model_config, "_commit_hash", None)
    environment = collect_environment()
    layer_count = getattr(model_config, "num_hidden_layers", None)
    if layer_count is None:
        layer_count = getattr(model_config, "n_layer", None)
    hidden_size = getattr(model_config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(model_config, "n_embd", None)
    if (
        type(layer_count) is not int
        or type(hidden_size) is not int
        or layer_count < 1
        or hidden_size < 1
    ):
        raise ValueError("Model config must define layer count and hidden size")
    num_layers = layer_count + 1
    feature_shape = (answer_count, num_layers, len(POOLING_STRATEGIES), hidden_size)
    question_shape = (
        len(question_ids),
        num_layers,
        len(POOLING_STRATEGIES),
        hidden_size,
    )
    run_config = {
        "generation_file_sha256": sha256_file(args.generation_file),
        "correctness_file_sha256": sha256_file(correctness_path),
        "model_name": model_name,
        "model_revision": model_revision,
        "model_loading": model_loading_identity(model),
        "environment": environment,
        "answer_counts": response_counts,
        "answer_feature_shape": feature_shape,
        "answer_feature_dtype": "float32",
    }
    checkpoint = QuestionCheckpoint(
        output_dir / "checkpoint.json", question_ids, run_config, args.resume
    )
    feature_path = output_dir / "answer_features.npy"
    question_feature_path = output_dir / "question_features.npy"
    ids_path = output_dir / "question_ids.npy"
    labels_path = output_dir / "question_correct.npy"
    answer_indices_path = output_dir / "answer_indices.npy"
    token_counts_path = output_dir / "answer_input_token_counts.npy"
    answer_counts_path = output_dir / "answer_counts.npy"
    array_paths = (
        feature_path,
        question_feature_path,
        ids_path,
        labels_path,
        answer_indices_path,
        token_counts_path,
        answer_counts_path,
    )
    if not checkpoint.resuming_existing_state and not args.resume:
        existing = [str(path) for path in array_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Output arrays already exist; pass --resume or choose another "
                f"--output-dir: {existing}"
            )
    feature_array = open_memmap(
        feature_path, feature_shape, np.float32, checkpoint.resuming_existing_state
    )
    question_features = open_memmap(
        question_feature_path,
        question_shape,
        np.float32,
        checkpoint.resuming_existing_state,
    )
    answer_indices = open_memmap(
        answer_indices_path, (answer_count,), np.int32, checkpoint.resuming_existing_state
    )
    input_token_counts = open_memmap(
        token_counts_path, (answer_count,), np.int32, checkpoint.resuming_existing_state
    )
    if not checkpoint.resuming_existing_state:
        np.save(ids_path, np.asarray(question_ids, dtype=f"<U{max(map(len, question_ids))}"))
        np.save(labels_path, np.asarray([correctness[qid] for qid in question_ids], dtype=np.int8))
        np.save(answer_counts_path, np.asarray(response_counts, dtype=np.int64))
    else:
        if not ids_path.exists() or not labels_path.exists() or not answer_counts_path.exists():
            raise FileNotFoundError("Question ID, label, or answer-count sidecar is missing")
        saved_ids = np.load(ids_path, allow_pickle=False).astype(str).tolist()
        saved_labels = np.load(labels_path, allow_pickle=False)
        saved_counts = np.load(answer_counts_path, allow_pickle=False)
        if (
            saved_ids != question_ids
            or not np.array_equal(saved_labels, [correctness[qid] for qid in question_ids])
            or not np.array_equal(saved_counts, response_counts)
        ):
            raise ValueError("Saved question sidecars do not match current inputs")

    metadata = {
        "input_file": str(args.generation_file),
        "correctness_file": str(correctness_path),
        "model_path": str(model_dir),
        "model": model_name,
        "model_revision": model_revision,
        **loading_metadata,
        "environment": environment,
        "tokenizer_call": "add_special_tokens=True, return_offsets_mapping=True",
        "prompt_format": "saved few-shot prompt plus Question/Answer raw text",
        "answer_boundary": (
            "all non-empty tokenizer offsets overlapping the answer span; "
            "boundary-crossing tokens included"
        ),
        "causal_alignment": (
            "hidden state at predictor position p-1 represents the context "
            "used to predict answer token p"
        ),
        "pooling_alignment": (
            "first and last pool the hidden states at the predictor positions "
            "for the first and last selected answer tokens; mean and max pool "
            "all selected predictor positions"
        ),
        "pooling_strategies": list(POOLING_STRATEGIES),
        "feature_axes": [
            "answer",
            "hidden_state_index",
            "pooling_strategy",
            "hidden_dimension",
        ],
        "layer_index_convention": (
            "indices refer to the hidden_states tuple returned by the model: "
            "index 0 is the embedding output and subsequent indices are "
            "architecture-specific layer outputs; final normalization behavior "
            "is model-family and Transformers-version specific"
        ),
        "question_aggregation": (
            "unweighted mean of all available answer-level feature vectors per question"
        ),
        "question_indexing": "lexicographically sorted question IDs",
        "num_questions": len(question_ids),
        "num_answers": answer_count,
        "num_hidden_state_indices": num_layers,
        "hidden_size": hidden_size,
        "batch_size": args.batch_size,
        "answer_feature_dtype": str(feature_array.dtype),
        "question_feature_dtype": str(question_features.dtype),
        "answer_feature_shape": list(feature_array.shape),
        "question_feature_shape": list(question_features.shape),
        "report_file": str(output_dir / "report.md"),
        "resume_checkpoint": str(output_dir / "checkpoint.json"),
        "responses_regenerated": False,
        "correctness_target": (
            "separate low-temperature reference-based exact-match label; "
            "not used to create answer-level labels"
        ),
    }
    detail_dir = output_dir / "question_details"
    detail_dir.mkdir(exist_ok=True)
    minimum_norm = np.full((num_layers, len(POOLING_STRATEGIES)), np.inf)
    maximum_norm = np.full((num_layers, len(POOLING_STRATEGIES)), -np.inf)
    norm_sums = np.zeros((num_layers, len(POOLING_STRATEGIES)), dtype=np.float64)
    completed_norms = 0
    for question_index, question_id in enumerate(question_ids):
        start, stop = int(offsets[question_index]), int(offsets[question_index + 1])
        if checkpoint.is_completed(question_index):
            norms = np.linalg.norm(
                question_features[question_index].astype(np.float64), axis=-1
            )
            minimum_norm = np.minimum(minimum_norm, norms)
            maximum_norm = np.maximum(maximum_norm, norms)
            norm_sums += norms
            completed_norms += 1
            continue
        entry = generations[question_id]
        responses = entry["high_temp_generations"]["responses"]
        details_path = detail_dir / f"{question_index:08d}.jsonl"
        temporary_path = details_path.with_name(details_path.name + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as details_file:
            for answer_index, response in enumerate(responses):
                prompt = build_prompt(few_shot_prompt, entry["question"])
                features, positions, input_token_count = extract_record(
                    model, tokenizer, prompt, response["response"]
                )
                if (
                    features.shape != question_shape[1:]
                    or not np.isfinite(features).all()
                ):
                    raise ValueError(
                        f"Unexpected extracted feature shape for {question_id}"
                    )
                feature_array[start + answer_index] = features
                answer_indices[start + answer_index] = answer_index
                input_token_counts[start + answer_index] = input_token_count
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
        question_features[question_index] = mean_rows(feature_array, start, stop)
        feature_array.flush()
        question_features.flush()
        answer_indices.flush()
        input_token_counts.flush()
        temporary_path.replace(details_path)
        checkpoint.mark_completed(question_index)
        norms = np.linalg.norm(
            question_features[question_index].astype(np.float64), axis=-1
        )
        minimum_norm = np.minimum(minimum_norm, norms)
        maximum_norm = np.maximum(maximum_norm, norms)
        norm_sums += norms
        completed_norms += 1
        print(
            f"Completed question {question_index + 1}/{len(question_ids)}: "
            f"{question_id}"
        )

    mean_norms = norm_sums / completed_norms
    analysis = {
        "minimum_mean_feature_norm": float(minimum_norm.min()),
        "maximum_mean_feature_norm": float(maximum_norm.max()),
        "mean_feature_norm_by_layer_pooling": mean_norms.tolist(),
    }
    metadata["analysis"] = analysis
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(metadata, analysis, output_dir / "report.md")
    print(f"Saved answer features to {feature_path}")
    print(f"Saved question features to {question_feature_path}")
    print(f"Saved extraction metadata to {output_dir / 'metadata.json'}")
    print(f"Saved report to {output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
