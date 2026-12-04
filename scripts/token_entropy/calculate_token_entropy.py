"""Calculate teacher-forced next-token predictive entropy for saved answers."""
import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from uncertainty.models import load_quantized_causal_lm
from uncertainty.hidden_states.checkpoint import QuestionCheckpoint
from uncertainty.token_uncertainty.predictive_entropy import (
    build_prompt,
    score_entropy,
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--correctness", type=Path)
    parser.add_argument("--boundary-audit", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-report", type=Path)
    args = parser.parse_args(argv)
    scores_path = args.scores or args.input.with_name(
        f"{args.input.stem}_teacher_forced_scores.json"
    )
    correctness_path = args.correctness or args.input.with_name(
        f"{args.input.stem}_low_temp_correctness.json"
    )
    boundary_path = args.boundary_audit or args.input.with_name(
        f"{args.input.stem}_boundary_audit.json"
    )
    output_json = args.output_json or args.input.with_name(
        f"{args.input.stem}_token_entropy.json"
    )
    output_csv = args.output_csv or args.input.with_name(
        f"{args.input.stem}_token_entropy_question.csv"
    )
    output_report = args.output_report or args.input.with_name(
        f"{args.input.stem}_token_entropy_report.md"
    )
    generation_data = load_json(args.input)
    scores_data = load_json(scores_path)
    low_temp_data = load_json(correctness_path)
    boundary_data = load_json(boundary_path)
    generations = generation_data.get("generations")
    scores = scores_data.get("questions")
    low_temp_questions = low_temp_data.get("questions")
    if not isinstance(generations, dict) or not generations:
        raise ValueError("Generation input must contain questions")
    if not isinstance(scores, dict) or set(scores) != set(generations):
        raise ValueError("Teacher-forced score IDs do not match generations")
    if not isinstance(low_temp_questions, list):
        raise ValueError("Low-temperature correctness must contain a questions list")
    question_count = len(generations)
    correctness = {
        item["question_id"]: int(item["correct"])
        for item in low_temp_questions
        if isinstance(item, dict)
        and isinstance(item.get("question_id"), str)
        and item.get("correct") in {0, 1}
    }
    if len(correctness) != len(low_temp_questions) or set(correctness) != set(generations):
        raise ValueError("Low-temperature correctness IDs do not match generations")

    answer_count = sum(
        len(record.get("high_temp_generations", {}).get("responses", []))
        for record in generations.values()
        if isinstance(record, dict)
        and isinstance(record.get("high_temp_generations"), dict)
        and isinstance(record["high_temp_generations"].get("responses"), list)
    )
    boundary_summary = boundary_data.get("summary")
    if not isinstance(boundary_summary, dict):
        raise ValueError("Boundary audit lacks summary")
    boundary_cases = boundary_data.get("boundary_crossing_cases")
    first_token_cases = boundary_data.get("first_scored_token_before_boundary_cases")
    if not isinstance(boundary_cases, list) or not isinstance(first_token_cases, list):
        raise ValueError("Boundary audit case lists are invalid")
    boundary_case_keys = [
        (case.get("question_id"), case.get("answer_index"))
        for case in boundary_cases
        if isinstance(case, dict)
    ]
    if len(boundary_case_keys) != len(boundary_cases) or len(
        set(boundary_case_keys)
    ) != len(boundary_case_keys):
        raise ValueError("Boundary audit contains invalid or duplicate cases")
    if (
        boundary_summary.get("answers_audited") != answer_count
        or boundary_summary.get("answers_with_boundary_crossing_token")
        != len(boundary_cases)
        or boundary_summary.get("answers_with_first_scored_token_before_boundary")
        != len(first_token_cases)
    ):
        raise ValueError("Boundary audit counts do not match its case lists")

    few_shot_prompt = generation_data.get("metadata", {}).get("few_shot_prompt")
    if not isinstance(few_shot_prompt, str):
        raise ValueError("Generation metadata lacks few_shot_prompt")

    model_dir = args.model_dir
    tokenizer, model, model_dir = load_quantized_causal_lm(model_dir)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    question_output_dir = output_json.parent / (
        output_json.stem + ".questions"
    )
    question_output_dir.mkdir(parents=True, exist_ok=True)
    question_ids = sorted(generations)
    run_config = {
        "input": str(args.input.resolve()),
        "input_size": args.input.stat().st_size,
        "input_mtime_ns": args.input.stat().st_mtime_ns,
        "scores": str(scores_path.resolve()),
        "scores_size": scores_path.stat().st_size,
        "scores_mtime_ns": scores_path.stat().st_mtime_ns,
        "correctness": str(correctness_path.resolve()),
        "correctness_size": correctness_path.stat().st_size,
        "correctness_mtime_ns": correctness_path.stat().st_mtime_ns,
        "boundary_audit": str(boundary_path.resolve()),
        "boundary_size": boundary_path.stat().st_size,
        "boundary_mtime_ns": boundary_path.stat().st_mtime_ns,
        "model_dir": str(model_dir),
    }
    checkpoint = QuestionCheckpoint(
        output_json.with_name(output_json.name + ".checkpoint.json"),
        question_ids,
        run_config,
        args.resume,
    )
    question_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    boundary_cases = {
        (case["question_id"], case["answer_index"])
        for case in boundary_cases
    }
    for question_index, question_id in enumerate(question_ids):
        question_path = question_output_dir / f"{question_index:08d}.json"
        if checkpoint.is_completed(question_index):
            with question_path.open("r", encoding="utf-8") as file:
                cached = json.load(file)
            question_rows.append(cached["question"])
            continue
        record = generations[question_id]
        question = record.get("question")
        responses = record.get("high_temp_generations", {}).get("responses")
        if not isinstance(question, str) or not isinstance(responses, list) or not responses:
            raise ValueError(f"Invalid responses for {question_id}")
        score_answers = scores[question_id].get("answers")
        if not isinstance(score_answers, list) or len(score_answers) != len(responses):
            raise ValueError(f"Invalid saved scores for {question_id}")
        prompt = build_prompt(few_shot_prompt, question)
        means: list[float] = []
        question_outputs: list[dict[str, Any]] = []
        question_failures: list[dict[str, Any]] = []
        for answer_index, response_record in enumerate(responses):
            answer = response_record.get("response")
            saved_answer = score_answers[answer_index]
            if not isinstance(answer, str) or saved_answer.get("index") != answer_index:
                raise ValueError(f"Answer ordering mismatch for {question_id}:{answer_index}")
            expected_positions = saved_answer["raw_text_only"]["answer_token_positions"]
            try:
                result = score_entropy(
                    model,
                    tokenizer,
                    prompt,
                    answer,
                    expected_positions,
                )
                result.update(
                    {
                        "question_id": question_id,
                        "answer_index": answer_index,
                        "response": answer,
                        "boundary_crossing_token": (
                            question_id,
                            answer_index,
                        )
                        in boundary_cases,
                    }
                )
                question_outputs.append(result)
                means.append(result["mean_token_entropy_nats"])
            except Exception as error:
                question_failures.append(
                    {
                        "question_id": question_id,
                        "answer_index": answer_index,
                        "reason": type(error).__name__,
                        "message": str(error),
                    }
                )
        if question_failures:
            failures.extend(question_failures)
            continue
        question_row = {
            "question_id": question_id,
            "mean_token_entropy": float(sum(means) / len(means)),
            "std_token_entropy": float(
                torch.tensor(means, dtype=torch.float64).std(unbiased=False)
            ),
            "correct": correctness[question_id],
        }
        temporary_question_path = question_path.with_name(
            question_path.name + ".tmp"
        )
        temporary_question_path.write_text(
            json.dumps(
                {"question": question_row, "answers": question_outputs},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary_question_path.replace(question_path)
        checkpoint.mark_completed(question_index)
        question_rows.append(question_row)

    if failures:
        raise ValueError(f"Expected {answer_count} successful answers; failures: {failures}")
    if len(question_rows) != question_count:
        raise ValueError(f"Expected {question_count} question-level rows")

    independent_entropy_checks = 0
    for question_index in range(len(question_ids)):
        with (question_output_dir / f"{question_index:08d}.json").open(
            "r", encoding="utf-8"
        ) as file:
            saved_question = json.load(file)
        independent_entropy_checks += sum(
            len(answer["independent_entropy_verification"])
            for answer in saved_question["answers"]
        )
    output_metadata = {
        "input_file": str(args.input),
        "teacher_forced_scores_file": str(scores_path),
        "low_temperature_correctness_file": str(correctness_path),
        "boundary_audit_file": str(boundary_path),
        "model_dir": str(model_dir),
        "model": model_dir.name,
        "model_path": str(model_dir.resolve()),
        "model_revision": "unavailable",
        "quantization": "4-bit NF4 with double quantization",
        "compute_dtype": "float16",
        "device_map": "auto",
        "tokenizer_call": "add_special_tokens=True, return_offsets_mapping=True",
        "probability_convention": "raw model softmax; no temperature/top-k/top-p filtering",
        "entropy_formula": "H = -sum(exp(log_softmax(z)) * log_softmax(z))",
        "logarithm_base": "natural logarithm (nats)",
        "answer_boundary": "all tokens whose offsets overlap the answer span; crossing tokens included in full",
        "eos_handling": "EOS excluded; no EOS token appended",
        "question_aggregation": "unweighted mean of answer-level mean token entropies",
        "question_standard_deviation": "population standard deviation across answer-level means",
        "model_inference_rerun": True,
        "responses_regenerated": False,
        "num_questions": question_count,
        "num_answers": answer_count,
        "question_indexing": "lexicographically sorted question IDs",
        "resume_checkpoint": str(checkpoint.path),
    }
    output_validation = {
        "questions": question_count,
        "answers": answer_count,
        "scoring_failures": 0,
        "all_entropy_finite_nonnegative": True,
        "answer_token_counts_match_offsets": True,
        "causal_shift_verified": True,
        "selected_logits": "model logits_to_keep at positions p-1; no full sequence-by-vocabulary logits retained",
        "independent_entropy_checks": independent_entropy_checks,
        "boundary_crossing_answers": len(boundary_cases),
        "question_rows": len(question_rows),
    }
    temporary_output_path = output_json.with_name(
        output_json.name + ".tmp"
    )
    with temporary_output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(
            '{"metadata":'
            + json.dumps(output_metadata, ensure_ascii=False)
            + ',"validation":'
            + json.dumps(output_validation)
            + ',"answers":['
        )
        first_answer = True
        for question_index in range(len(question_ids)):
            with (question_output_dir / f"{question_index:08d}.json").open(
                "r", encoding="utf-8"
            ) as file:
                saved_question = json.load(file)
            for answer in saved_question["answers"]:
                if not first_answer:
                    output_file.write(",")
                output_file.write(json.dumps(answer, ensure_ascii=False))
                first_answer = False
        output_file.write("]}\n")
    temporary_output_path.replace(output_json)

    example_values = []
    if question_ids:
        with (question_output_dir / "00000000.json").open(
            "r", encoding="utf-8"
        ) as file:
            first_question = json.load(file)
        example_values = first_question["answers"][0][
            "independent_entropy_verification"
        ][:3]
    output = {
        "metadata": {
            **output_metadata,
        },
        "validation": output_validation,
    }
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question_id",
                "mean_token_entropy",
                "std_token_entropy",
                "correct",
            ],
        )
        writer.writeheader()
        writer.writerows(question_rows)

    report = [
        "# Phase 3 Experiment 1: Token Predictive Entropy",
        "",
        "## Method",
        "",
        "Each saved high-temperature answer was rescored with teacher forcing "
        f"using the local {model_dir.name} model in 4-bit NF4 quantization with "
        "float16 compute. For answer token position `p`, logits at `p-1` "
        "were used because a causal language model's position `p-1` predicts "
        "token `p`. Entropy was calculated from the full raw softmax "
        "distribution in natural-log units.",
        "",
        "Boundary-crossing tokens were included in full whenever their tokenizer "
        "offsets overlapped the answer span. EOS was not appended or included. "
        "Question-level means are unweighted means of the answer-level "
        "means; question-level standard deviation is the population standard "
        "deviation across the answer-level means, not a pooled token "
        "standard deviation.",
        "",
        "## Validation",
        "",
        f"- Questions: {question_count}",
        f"- Answers: {answer_count}",
        "- Scoring failures: 0",
        "- All entropy values finite and nonnegative: yes",
        "- Causal shift verified: yes (`logits[p-1]` predicts token `p`)",
        f"- Independent entropy checks: {output['validation']['independent_entropy_checks']}",
        "- Answer-token counts matched offset-derived positions: yes",
        f"- Boundary-crossing answers: {len(boundary_cases)}",
        "",
        "Example independent entropy checks:",
        "",
        "```json",
        json.dumps(example_values, indent=2),
        "```",
        "",
        "## Limitations",
        "",
        "These are raw model-softmax entropies, not the top-k/top-p-filtered "
        "sampling distribution used during generation. Four-bit quantization "
        "and reconstructed-text scoring introduce approximation. Boundary "
        "crossing is retained for consistency with the existing scorer, so "
        "these are not exact character-level answer-only entropies. EOS "
        "uncertainty is not represented because original EOS emission was not "
        "saved.",
    ]
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Questions scored: {question_count}")
    print(f"Answers scored: {answer_count}")
    print("Scoring failures: 0")
    print(f"Independent entropy checks: {output['validation']['independent_entropy_checks']}")
    print(f"Example entropy checks: {json.dumps(example_values)}")
    print(f"Saved: {output_json}, {output_csv}, {output_report}")


if __name__ == "__main__":
    main()
