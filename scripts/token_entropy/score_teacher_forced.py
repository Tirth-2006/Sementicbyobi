"""Teacher-force saved answers to estimate local-model sequence likelihoods."""
import argparse
import json
from pathlib import Path
from typing import Any

from uncertainty.config import resolve_model_dir
from uncertainty.hidden_states.checkpoint import QuestionCheckpoint
from uncertainty.models import (
    load_causal_lm,
    model_loading_metadata,
    model_loading_options_from_generation,
)
from uncertainty.utils.provenance import sha256_file
from uncertainty.token_uncertainty.teacher_forcing import (
    build_prompt,
    cluster_probabilities,
    entropy,
    log_normalize,
    score_text,
)


def load_inputs(
    input_path: Path,
    clusters_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load saved generations and existing semantic clusters."""
    with input_path.open("r", encoding="utf-8") as input_file:
        generations = json.load(input_file)
    with clusters_path.open("r", encoding="utf-8") as input_file:
        clusters = json.load(input_file)
    if not isinstance(generations.get("generations"), dict):
        raise ValueError("Generation file must contain a generations object")
    if not isinstance(clusters.get("questions"), dict):
        raise ValueError("Cluster file must contain a questions object")
    if set(generations["generations"]) != set(clusters["questions"]):
        raise ValueError("Generation and cluster question IDs do not match")
    return generations, clusters


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score saved answers with a selected local causal model"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--clusters", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    clusters_path = args.clusters or args.input.with_name(
        f"{args.input.stem}_clusters.json"
    )

    generations, cluster_data = load_inputs(args.input, clusters_path)
    few_shot_prompt = generations.get("metadata", {}).get("few_shot_prompt")
    if not isinstance(few_shot_prompt, str):
        raise ValueError("Saved metadata does not contain few_shot_prompt")
    question_ids = sorted(generations["generations"])
    if not question_ids:
        raise ValueError("Generation file contains no questions")

    model_dir = resolve_model_dir(args.model_dir)
    model_name = args.model_name or model_dir.name
    if (
        not model_name
        or model_name in {".", ".."}
        or Path(model_name).name != model_name
    ):
        raise ValueError("--model-name must be a non-empty name, not a path")
    output_dir = (args.output_dir or args.input.parent / "teacher_forced") / model_name
    question_output_dir = output_dir / "questions"
    question_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "teacher_forced_scores.json"
    loading_options = model_loading_options_from_generation(generations)
    run_config = {
        "input_sha256": sha256_file(args.input),
        "clusters_sha256": sha256_file(clusters_path),
        "model_name": model_name,
        "model_loading": loading_options,
    }
    checkpoint = QuestionCheckpoint(
        output_dir / "checkpoint.json", question_ids, run_config, args.resume
    )
    tokenizer, model, _ = load_causal_lm(model_dir, **loading_options)
    loading_metadata = model_loading_metadata(model)

    total_answers = 0
    failures: list[dict[str, Any]] = []
    for question_index, question_id in enumerate(question_ids):
        question_path = question_output_dir / f"{question_index:08d}.json"
        if checkpoint.is_completed(question_index):
            with question_path.open(encoding="utf-8") as file:
                cached = json.load(file)
            for result in cached["answers"]:
                total_answers += 1
                if "scoring_failure" in result:
                    failures.append(
                        {
                            "question_id": question_id,
                            "answer_index": result["index"],
                            **result["scoring_failure"],
                        }
                    )
            continue
        record = generations["generations"][question_id]
        question_record = cluster_data["questions"][question_id]
        question = record.get("question")
        responses = record.get("high_temp_generations", {}).get("responses")
        if (
            not isinstance(question, str)
            or not isinstance(responses, list)
            or not responses
        ):
            raise ValueError(f"Invalid generation record for {question_id!r}")
        if len(responses) != len(question_record.get("responses", [])):
            raise ValueError(f"Generation and cluster answer counts differ for {question_id!r}")

        prompt = build_prompt(few_shot_prompt, question)
        answer_results: list[dict[str, Any]] = []
        for answer_index, response_record in enumerate(responses):
            answer = response_record.get("response")
            if not isinstance(answer, str):
                raise ValueError(f"Invalid answer {question_id!r}:{answer_index}")
            total_answers += 1
            result: dict[str, Any] = {
                "index": answer_index,
                "response": answer,
                "raw_text_preserved": True,
            }
            try:
                raw = score_text(model, tokenizer, prompt, answer, False)
                eos = score_text(model, tokenizer, prompt, answer, True)
                result["raw_text_only"] = raw
                result["eos_inclusive_sensitivity"] = eos
            except Exception as error:
                result["scoring_failure"] = {
                    "reason": type(error).__name__,
                    "message": str(error),
                }
                failures.append(
                    {
                        "question_id": question_id,
                        "answer_index": answer_index,
                        "reason": type(error).__name__,
                        "message": str(error),
                    }
                )
            answer_results.append(result)

        successful = [result for result in answer_results if "raw_text_only" in result]
        if len(successful) != len(answer_results):
            raw_status = "failed"
        else:
            raw_scores = [
                result["raw_text_only"]["raw_sequence_log_likelihood"]
                for result in successful
            ]
            eos_scores = [
                result["eos_inclusive_sensitivity"]["raw_sequence_log_likelihood"]
                for result in successful
            ]
            normalized_raw = log_normalize(raw_scores)
            normalized_length = log_normalize(
                [
                    result["raw_text_only"]["length_normalized_log_likelihood"]
                    for result in successful
                ]
            )
            normalized_eos = log_normalize(eos_scores)
            for result, raw_weight, length_weight in zip(
                successful, normalized_raw, normalized_length
            ):
                result["raw_text_only"]["raw_sequence_weight"] = raw_weight
                result["raw_text_only"]["length_normalized_weight"] = length_weight
            for result, eos_weight in zip(successful, normalized_eos):
                result["eos_inclusive_sensitivity"]["raw_sequence_weight"] = (
                    eos_weight
                )
            raw_cluster_weights = cluster_probabilities(
                normalized_raw, question_record
            )
            length_cluster_weights = cluster_probabilities(
                normalized_length, question_record
            )
            eos_cluster_weights = cluster_probabilities(
                normalized_eos, question_record
            )
            raw_status = {
                "raw_sequence_weight_sum": sum(normalized_raw),
                "length_normalized_weight_sum": sum(normalized_length),
                "eos_inclusive_weight_sum": sum(normalized_eos),
                "raw_sequence_cluster_probability_sum": sum(raw_cluster_weights),
                "length_normalized_cluster_probability_sum": sum(
                    length_cluster_weights
                ),
                "eos_inclusive_cluster_probability_sum": sum(eos_cluster_weights),
                "raw_sequence_entropy_nats": entropy(raw_cluster_weights),
                "length_normalized_entropy_nats": entropy(length_cluster_weights),
                "eos_inclusive_entropy_nats": entropy(eos_cluster_weights),
                "empirical_entropy_nats": question_record["entropy_nats"],
                "raw_sequence_cluster_probabilities": raw_cluster_weights,
                "length_normalized_cluster_probabilities": length_cluster_weights,
                "eos_inclusive_cluster_probabilities": eos_cluster_weights,
            }

        question_output = {
            "question": question,
            "reconstructed_prompt": prompt,
            "answers": answer_results,
            "validation": raw_status,
        }
        temporary_path = question_path.with_name(question_path.name + ".tmp")
        temporary_path.write_text(
            json.dumps(question_output, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(question_path)
        checkpoint.mark_completed(question_index)

    answer_count = sum(
        len(generations["generations"][question_id]["high_temp_generations"]["responses"])
        for question_id in question_ids
    )
    if total_answers != answer_count:
        raise ValueError(f"Expected {answer_count} answers, found {total_answers}")
    output_metadata = {
        "input_file": str(args.input),
        "clusters_file": str(clusters_path),
        "model_dir": str(model_dir),
        "model_name": model_name,
        "model_revision": getattr(model.config, "_commit_hash", None),
        **loading_metadata,
        "prompt_format": "saved raw few-shot prompt plus Question/Answer text",
        "probability_convention": "raw model softmax, not top-k/top-p filtered",
        "primary_scoring": "saved answer text without EOS",
        "eos_sensitivity": (
            "EOS included as sensitivity analysis; original EOS emission is unknown"
        ),
        "length_normalization": (
            "mean answer-token log probability; not claimed as exact paper reproduction"
        ),
        "num_questions": len(question_ids),
        "num_answers": total_answers,
        "failure_count": len(failures),
        "question_indexing": "lexicographically sorted question IDs",
        "resume_checkpoint": str(output_dir / "checkpoint.json"),
    }
    output_validation = {
        "all_answers_scored": not failures,
        "all_scores_finite": not failures,
        "normalized_weights_sum_to_one": not failures,
        "cluster_probabilities_sum_to_one": not failures,
        "entropies_finite_nonnegative": not failures,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(output_path.name + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as output_file:
        output_file.write(
            '{"metadata":'
            + json.dumps(output_metadata, ensure_ascii=False)
            + ',"validation":'
            + json.dumps(output_validation)
            + ',"failures":'
            + json.dumps(failures, ensure_ascii=False)
            + ',"questions":{'
        )
        for question_index, question_id in enumerate(question_ids):
            if question_index:
                output_file.write(",")
            output_file.write(json.dumps(question_id, ensure_ascii=False) + ":")
            with (question_output_dir / f"{question_index:08d}.json").open(
                encoding="utf-8"
            ) as file:
                output_file.write(file.read().strip())
        output_file.write("}}\n")
    temporary_output.replace(output_path)

    print(f"Questions scored: {len(question_ids)}")
    print(f"Answers scored: {total_answers}")
    print(f"Scoring failures: {len(failures)}")
    print(f"Saved scores to: {output_path}")


if __name__ == "__main__":
    main()
