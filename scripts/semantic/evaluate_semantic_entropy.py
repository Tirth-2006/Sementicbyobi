"""Evaluate semantic entropy across an existing generated-answer dataset."""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from uncertainty.semantic.clustering import (
    ENTAILMENT_THRESHOLD,
    NLI_MODEL_NAME as MODEL_NAME,
    NLIModel,
    cluster_answers,
    load_nli_pipeline,
)
from uncertainty.semantic.semantic_entropy import calculate_entropy
from uncertainty.hidden_states.checkpoint import QuestionCheckpoint
from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config


def load_dataset(input_path: Path) -> Dict[str, Any]:
    """Load a generated dataset JSON file."""
    with input_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError(f"Input JSON must contain an object: {input_path}")
    return dataset


def load_question_from_entry(
    entry: Dict[str, Any],
    question_id: str,
) -> Tuple[str, List[str]]:
    """Extract one question and its high-temperature responses."""
    try:
        question = entry["question"]
        response_group = entry["high_temp_generations"]["responses"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Question {question_id!r} does not contain the expected "
            "high-temperature response structure"
        ) from error

    if not isinstance(question, str):
        raise ValueError(f"Question {question_id!r} has no valid question text")
    if not isinstance(response_group, list) or not response_group:
        raise ValueError(
            f"Question {question_id!r} has no valid response list"
        )

    responses: List[str] = []
    for index, item in enumerate(response_group):
        if not isinstance(item, dict):
            raise ValueError(
                f"Question {question_id!r} response {index} is not an object"
            )
        response = item.get("response")
        if not isinstance(response, str):
            raise ValueError(
                f"Question {question_id!r} response {index} does not "
                "contain a string 'response' field"
            )
        responses.append(response)

    return question, responses


def evaluate_dataset(
    nli: NLIModel,
    dataset: Dict[str, Any],
    source_file: Path,
    nli_model_name: str = MODEL_NAME,
    entailment_threshold: float = ENTAILMENT_THRESHOLD,
) -> Dict[str, Any]:
    """Cluster every question and calculate frequency-based entropy."""
    generations = dataset.get("generations")
    if not isinstance(generations, dict):
        raise ValueError("Input JSON must contain a 'generations' object")

    questions: Dict[str, Any] = {}
    for question_id, entry in generations.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Question {question_id!r} is not an object")

        question, answers = load_question_from_entry(entry, question_id)
        clusters, comparisons = cluster_answers(
            nli, question, answers, entailment_threshold
        )
        questions[question_id] = {
            "question": question,
            "reference_answers": entry.get("reference_answers", []),
            "responses": [
                {"index": index, "response": answer}
                for index, answer in enumerate(answers)
            ],
            "clusters": [
                {
                    "indices": cluster,
                    "responses": [answers[index] for index in cluster],
                    "size": len(cluster),
                }
                for cluster in clusters
            ],
            "entropy_nats": calculate_entropy(clusters, len(answers)),
            "num_responses": len(answers),
            "num_pairs": len(comparisons),
            "mutually_entailing_pairs": sum(
                item["mutually_entail"] for item in comparisons
            ),
            "pairwise_comparisons": comparisons,
        }

    return {
        "metadata": {
            "source_file": str(source_file),
            "model": nli_model_name,
            "clustering": "greedy_complete_linkage",
            "entailment_threshold": entailment_threshold,
            "entropy": "frequency_based_shannon_entropy",
            "num_questions": len(questions),
        },
        "questions": questions,
    }


def save_results(output_path: Path, results: Dict[str, Any]) -> None:
    """Save dataset-wide evaluation results as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


def evaluate_dataset_checkpointed(
    input_path: Path,
    output_path: Path,
    nli_model_name: str,
    resume: bool,
    entailment_threshold: float = ENTAILMENT_THRESHOLD,
) -> int:
    """Evaluate one question at a time and persist resumable result chunks."""
    dataset = load_dataset(input_path)
    generations = dataset.get("generations")
    if not isinstance(generations, dict) or not generations:
        raise ValueError("Input JSON must contain a non-empty generations object")
    question_ids = sorted(generations)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    question_dir = output_path.parent / f"{output_path.stem}.questions"
    question_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = QuestionCheckpoint(
        output_path.with_name(output_path.name + ".checkpoint.json"),
        question_ids,
        {
            "input": str(input_path.resolve()),
            "input_size": input_path.stat().st_size,
            "input_mtime_ns": input_path.stat().st_mtime_ns,
            "nli_model": nli_model_name,
            "entailment_threshold": entailment_threshold,
        },
        resume,
    )
    pending = [
        index
        for index in range(len(question_ids))
        if not checkpoint.is_completed(index)
    ]
    nli = None
    if pending:
        print(f"Loading NLI model {nli_model_name}...")
        nli = load_nli_pipeline(nli_model_name)
    entailment_index = (
        getattr(nli, "entailment_label_index", None)
        if nli is not None
        else None
    )

    for question_index in pending:
        question_id = question_ids[question_index]
        entry = generations[question_id]
        if not isinstance(entry, dict):
            raise ValueError(f"Question {question_id!r} is not an object")
        question, answers = load_question_from_entry(entry, question_id)
        if nli is None:
            raise RuntimeError("NLI model was not initialized")
        clusters, comparisons = cluster_answers(
            nli, question, answers, entailment_threshold
        )
        question_result = {
            "question": question,
            "reference_answers": entry.get("reference_answers", []),
            "responses": [
                {"index": index, "response": answer}
                for index, answer in enumerate(answers)
            ],
            "clusters": [
                {
                    "indices": cluster,
                    "responses": [answers[index] for index in cluster],
                    "size": len(cluster),
                }
                for cluster in clusters
            ],
            "entropy_nats": calculate_entropy(clusters, len(answers)),
            "num_responses": len(answers),
            "num_pairs": len(comparisons),
            "mutually_entailing_pairs": sum(
                item["mutually_entail"] for item in comparisons
            ),
            "pairwise_comparisons": comparisons,
        }
        question_path = question_dir / f"{question_index:08d}.json"
        temporary_path = question_path.with_name(question_path.name + ".tmp")
        temporary_path.write_text(
            json.dumps(question_result, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(question_path)
        checkpoint.mark_completed(question_index)

    metadata = {
        "source_file": str(input_path),
        "model": nli_model_name,
        "clustering": "greedy_complete_linkage",
        "entailment_threshold": entailment_threshold,
        "entailment_label_index": entailment_index,
        "entropy": "frequency_based_shannon_entropy",
        "num_questions": len(question_ids),
        "question_indexing": "lexicographically sorted question IDs",
        "resume_checkpoint": str(checkpoint.path),
    }
    temporary_output = output_path.with_name(output_path.name + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as file:
        file.write(
            '{"metadata":'
            + json.dumps(metadata, ensure_ascii=False)
            + ',"questions":{'
        )
        for question_index, question_id in enumerate(question_ids):
            if question_index:
                file.write(",")
            file.write(json.dumps(question_id, ensure_ascii=False) + ":")
            with (question_dir / f"{question_index:08d}.json").open(
                "r", encoding="utf-8"
            ) as question_file:
                file.write(question_file.read().strip())
        file.write("}}\n")
    temporary_output.replace(output_path)
    return len(question_ids)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic entropy on generated answer data"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--nli-model")
    parser.add_argument(
        "--entailment-threshold",
        type=float,
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        config = load_yaml_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    semantic_config = config.get("semantic", {})
    if not isinstance(semantic_config, dict):
        parser.error("Configuration section 'semantic' must be an object")
    nli_model = args.nli_model or semantic_config.get("nli_model", MODEL_NAME)
    entailment_threshold = (
        args.entailment_threshold
        if args.entailment_threshold is not None
        else semantic_config.get("entailment_threshold", ENTAILMENT_THRESHOLD)
    )
    if not isinstance(nli_model, str) or not nli_model:
        parser.error("The configured NLI model must be a non-empty string")
    if not isinstance(entailment_threshold, (int, float)):
        parser.error("The configured entailment threshold must be numeric")
    output_path = args.output or args.input.with_name(
        f"{args.input.stem}_clusters.json"
    )

    count = evaluate_dataset_checkpointed(
        args.input,
        output_path,
        nli_model,
        args.resume,
        float(entailment_threshold),
    )
    print(f"Evaluated {count} questions")
    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()
