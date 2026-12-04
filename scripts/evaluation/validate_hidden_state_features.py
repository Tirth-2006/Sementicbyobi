"""Independently validate hidden-state feature artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np


EXPECTED_POOLING = 4
AGGREGATION_TOLERANCE = 1e-6
EXPECTED_POOLING_LABELS = ("first", "last", "mean", "max")
EXPECTED_FEATURE_AXES = (
    "answer",
    "hidden_state_index",
    "pooling_strategy",
    "hidden_dimension",
)
def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--question-features", type=Path, required=True
    )
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args(argv)
    generation = load_json(args.generation)
    correctness = load_json(args.correctness)
    metadata = load_json(args.metadata)
    generation_questions = generation.get("generations")
    correctness_questions = correctness.get("questions")
    if not isinstance(generation_questions, dict) or not generation_questions:
        raise ValueError("Generation artifact must contain questions")
    if not isinstance(correctness_questions, list):
        raise ValueError("Correctness artifact must contain a questions list")
    if metadata.get("num_questions") != len(generation_questions):
        raise ValueError("Metadata question count is invalid")
    expected_answers = 0
    for question_id, entry in generation_questions.items():
        high_temp = entry.get("high_temp_generations") if isinstance(entry, dict) else None
        responses = high_temp.get("responses") if isinstance(high_temp, dict) else None
        if not isinstance(responses, list):
            raise ValueError(f"{question_id} generation answers are invalid")
        expected_answers += len(responses)
    if metadata.get("num_answers") != expected_answers:
        raise ValueError("Metadata answer count is invalid")
    if (
        not isinstance(metadata.get("num_hidden_state_indices"), int)
        or metadata["num_hidden_state_indices"] <= 0
        or not isinstance(metadata.get("hidden_size"), int)
        or metadata["hidden_size"] <= 0
    ):
        raise ValueError("Metadata hidden-state dimensions are invalid")
    if tuple(metadata.get("pooling_strategies", ())) != EXPECTED_POOLING_LABELS:
        raise ValueError("Metadata pooling labels are invalid or misordered")
    if tuple(metadata.get("feature_axes", ())) != EXPECTED_FEATURE_AXES:
        raise ValueError("Metadata feature axes are invalid")
    if not isinstance(metadata.get("layer_index_convention"), str) or not metadata[
        "layer_index_convention"
    ]:
        raise ValueError("Metadata layer-index convention is invalid")
    correctness_by_id: dict[str, int] = {}
    for item in correctness_questions:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("question_id"), str)
            or type(item.get("correct")) is not int
            or item["correct"] not in (0, 1)
            or item["question_id"] in correctness_by_id
        ):
            raise ValueError("Correctness records must have unique binary labels")
        correctness_by_id[item["question_id"]] = item["correct"]
    if set(correctness_by_id) != set(generation_questions):
        raise ValueError("Correctness IDs do not match generation IDs")

    if args.features.suffix == ".npz":
        answer_data = np.load(args.features, allow_pickle=True)
        question_data = np.load(args.question_features, allow_pickle=False)
        answer_features = answer_data["features"]
        answer_ids = answer_data["question_id"].astype(str)
        answer_indices = answer_data["answer_index"]
        answer_positions = answer_data["answer_token_positions"]
        input_token_counts = answer_data["input_token_count"]
        question_features = question_data["features"]
        question_ids = question_data["question_id"].astype(str)
        saved_correct = question_data["correct"]
    else:
        answer_features = np.load(
            args.features, mmap_mode="r", allow_pickle=False
        )
        question_features = np.load(
            args.question_features, mmap_mode="r", allow_pickle=False
        )
        sidecar_dir = args.features.parent
        question_ids = np.load(
            sidecar_dir / "question_ids.npy", allow_pickle=False
        ).astype(str)
        saved_correct = np.load(
            sidecar_dir / "question_correct.npy", allow_pickle=False
        )
        answer_counts = np.load(
            sidecar_dir / "answer_counts.npy", allow_pickle=False
        )
        answer_indices = np.load(
            sidecar_dir / "answer_indices.npy", mmap_mode="r", allow_pickle=False
        )
        answer_positions = None
        input_token_counts = np.load(
            sidecar_dir / "answer_input_token_counts.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        if (
            answer_counts.ndim != 1
            or len(answer_counts) != len(question_ids)
            or np.any(answer_counts <= 0)
            or int(answer_counts.sum()) != answer_features.shape[0]
        ):
            raise ValueError("Answer counts do not match the feature rows")
        answer_ids = np.repeat(question_ids, answer_counts)
    if answer_ids.ndim != 1 or answer_indices.ndim != 1:
        raise ValueError("Answer mapping arrays must be one-dimensional")
    if (
        answer_positions is not None and answer_positions.ndim != 1
    ) or input_token_counts.ndim != 1:
        raise ValueError(
            "Answer token positions and input token counts must be one-dimensional"
        )
    if question_ids.ndim != 1 or saved_correct.ndim != 1:
        raise ValueError(
            "Question IDs and correctness arrays must be one-dimensional"
        )

    if answer_features.ndim != 4 or answer_features.shape[0] != expected_answers:
        raise ValueError(f"Unexpected per-answer feature shape: {answer_features.shape}")
    if answer_features.shape[1:] != (
        metadata["num_hidden_state_indices"],
        EXPECTED_POOLING,
        metadata["hidden_size"],
    ):
        raise ValueError(f"Per-answer dimensions disagree with metadata: {answer_features.shape}")
    if answer_features.shape[2] != EXPECTED_POOLING:
        raise ValueError("Per-answer feature artifact lacks four pooling strategies")
    if question_features.shape != (
        len(generation_questions),
        metadata["num_hidden_state_indices"],
        EXPECTED_POOLING,
        metadata["hidden_size"],
    ):
        raise ValueError(f"Unexpected question feature shape: {question_features.shape}")
    if metadata.get("answer_feature_shape") != list(answer_features.shape):
        raise ValueError("Metadata answer_feature_shape does not match the array")
    if metadata.get("question_feature_shape") != list(question_features.shape):
        raise ValueError("Metadata question_feature_shape does not match the array")
    if metadata.get("answer_feature_dtype") != str(answer_features.dtype):
        raise ValueError("Metadata answer_feature_dtype does not match the array")
    if metadata.get("question_feature_dtype") != str(question_features.dtype):
        raise ValueError("Metadata question_feature_dtype does not match the array")
    if metadata.get("num_hidden_state_indices") != answer_features.shape[1]:
        raise ValueError(
            "Metadata num_hidden_state_indices does not match the arrays"
        )
    if metadata.get("hidden_size") != answer_features.shape[3]:
        raise ValueError("Metadata hidden_size does not match the arrays")
    if metadata.get("num_questions") != question_features.shape[0]:
        raise ValueError("Metadata num_questions does not match the array")
    if metadata.get("num_answers") != answer_features.shape[0]:
        raise ValueError("Metadata num_answers does not match the array")
    if answer_features.shape[1:] != question_features.shape[1:]:
        raise ValueError("Per-answer and question feature dimensions disagree")
    if set(answer_ids) != set(generation_questions):
        raise ValueError("Answer feature IDs do not match generation IDs")
    if len(set(question_ids)) != len(generation_questions):
        raise ValueError("Question feature IDs are duplicated")
    if set(question_ids) != set(generation_questions):
        raise ValueError("Question feature IDs do not match generation IDs")
    if set(answer_ids) != set(generation_questions):
        raise ValueError("Answer feature IDs do not match generation IDs")
    for question_id, entry in generation_questions.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{question_id} generation entry is invalid")
        high_temp = entry.get("high_temp_generations")
        responses = (
            high_temp.get("responses")
            if isinstance(high_temp, dict)
            else None
        )
        if not isinstance(responses, list):
            raise ValueError(f"{question_id} generation source has invalid answers")
    expected_answer_keys = {
        (question_id, answer_index)
        for question_id, entry in generation_questions.items()
        for answer_index, _ in enumerate(
            entry["high_temp_generations"]["responses"]
        )
    }
    actual_answer_keys = {
        (str(answer_ids[index]), int(answer_indices[index]))
        for index in range(len(answer_ids))
    }
    if actual_answer_keys != expected_answer_keys:
        raise ValueError(
            "Answer-feature rows do not map exactly to generation "
            "(question_id, answer_index) records"
        )
    if (
        (answer_positions is not None and len(answer_positions) != expected_answers)
        or len(answer_indices) != expected_answers
        or len(input_token_counts) != expected_answers
    ):
        raise ValueError("Per-answer mapping arrays have invalid lengths")
    if len(question_ids) != len(saved_correct):
        raise ValueError("Question IDs and correctness arrays have different lengths")
    expected_correct = np.asarray(
        [correctness_by_id[question_id] for question_id in question_ids],
        dtype=np.int8,
    )
    if not np.array_equal(saved_correct, expected_correct):
        raise ValueError(
            "Question feature correctness labels do not match source labels by "
            "question ID"
        )
    for array in (answer_features, question_features):
        for start in range(0, len(array), 256):
            if not np.isfinite(array[start : start + 256]).all():
                raise ValueError("Feature arrays contain non-finite values")

    for question_index, question_id in enumerate(question_ids):
        indices = np.flatnonzero(answer_ids == question_id)
        expected_count = len(
            generation_questions[question_id]["high_temp_generations"]["responses"]
        )
        if len(indices) != expected_count:
            raise ValueError(
                f"{question_id} has {len(indices)} answer features, "
                f"expected {expected_count}"
            )
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in answer_indices[indices]
        ):
            raise ValueError(f"{question_id} has non-integer answer indices")
        observed_indices = sorted(int(value) for value in answer_indices[indices])
        if observed_indices != list(range(expected_count)):
            raise ValueError(f"{question_id} answer indices are not contiguous from zero")
        expected_answers = generation_questions[question_id].get(
            "high_temp_generations", {}
        ).get("responses")
        if not isinstance(expected_answers, list) or len(expected_answers) != expected_count:
            raise ValueError(f"{question_id} generation answers are invalid")
        observed_records = {
            int(answer_indices[index]): answer_ids[index] for index in indices
        }
        if set(observed_records) != set(range(expected_count)):
            raise ValueError(f"{question_id} answer mapping is incomplete")
        if answer_positions is None:
            detail_path = (
                args.features.parent
                / "question_details"
                / f"{question_index:08d}.jsonl"
            )
            with detail_path.open(encoding="utf-8") as detail_file:
                details = [json.loads(line) for line in detail_file if line.strip()]
            if len(details) != expected_count or any(
                item.get("answer_index") != index
                for index, item in enumerate(details)
            ):
                raise ValueError(f"{question_id} detail records are incomplete")
            positions_by_index = {
                item["answer_index"]: item["answer_token_positions"]
                for item in details
            }
        else:
            positions_by_index = None
        rebuilt = np.asarray(answer_features[indices], dtype=np.float32).mean(axis=0)
        difference = np.max(np.abs(rebuilt - question_features[question_index]))
        if difference > AGGREGATION_TOLERANCE:
            raise ValueError(
                f"{question_id} aggregation differs by {difference:.3e}, "
                f"above {AGGREGATION_TOLERANCE:.1e}"
            )
        for index in indices:
            if positions_by_index is not None:
                positions_raw = positions_by_index[int(answer_indices[index])]
            elif answer_positions is not None:
                positions_raw = answer_positions[index]
            else:
                raise RuntimeError("Answer token position source is unavailable")
            if not isinstance(positions_raw, (list, np.ndarray)):
                raise ValueError(f"{question_id} has invalid answer positions")
            if any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                for value in positions_raw
            ):
                raise ValueError(f"{question_id} has non-integer answer positions")
            positions = [int(value) for value in positions_raw]
            input_count = input_token_counts[index]
            if (
                isinstance(input_count, (bool, np.bool_))
                or not isinstance(input_count, (int, np.integer))
                or input_count <= 0
            ):
                raise ValueError(f"{question_id} has invalid input token count")
            if not positions or positions[0] <= 0 or any(
                current <= previous or current >= input_count
                for previous, current in zip(positions, positions[1:])
            ) or positions[-1] >= input_count:
                raise ValueError(f"{question_id} has invalid causal token positions")
            predictor_positions = [position - 1 for position in positions]
            if any(
                predictor < 0 or predictor >= input_count
                for predictor in predictor_positions
            ):
                raise ValueError(
                    f"{question_id} has invalid causal predictor positions"
                )

    print("Validation passed")
    print(f"Questions: {len(question_ids)}")
    print(f"Answers: {len(answer_ids)}")
    print(f"Per-answer shape: {answer_features.shape}")
    print(f"Question shape: {question_features.shape}")
    print(f"Aggregation tolerance: {AGGREGATION_TOLERANCE:.1e}")
    print("Answer indices: contiguous from zero for every question")
    print("Finite feature values: yes")
    print("Causal predictor positions: valid")
    print(
        "Tokenizer/model recomputation: not performed; this validator checks "
        "stored positions and counts but does not reload the model or tokenizer"
    )


if __name__ == "__main__":
    main()
