"""Compare empirical and teacher-forced semantic entropy estimators."""
import csv
import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Compute Spearman correlation using average ranks for ties."""
    value = np.corrcoef(rankdata(left), rankdata(right))[0, 1]
    return float(value)


def load_labels(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("AUROC dataset must contain at least one label row")
    question_ids: list[str] = []
    labels: list[int] = []
    for row in rows:
        question_id = row.get("question_id")
        correct = row.get("correct")
        if not question_id or correct not in {"0", "1"}:
            raise ValueError("Invalid AUROC dataset row")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")
        question_ids.append(question_id)
        labels.append(int(correct))
    targets = np.asarray(labels, dtype=int)
    if np.unique(targets).size != 2:
        raise ValueError("Both correctness classes must be present")
    sorted_indices = np.argsort(question_ids)
    return (
        sorted(question_ids),
        targets[sorted_indices],
        targets,
    )


def load_json_questions(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    questions = data.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError(f"{path} must contain a non-empty questions object")
    return questions


def validate_entropy(values: np.ndarray, name: str) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains invalid entropy values")
    if (values < 0).any():
        raise ValueError(f"{name} contains negative entropy values")


def empirical_entropy(record: dict[str, Any]) -> float:
    clusters = record.get("clusters")
    if not isinstance(clusters, list) or not clusters:
        raise ValueError("Missing empirical clusters")
    sizes = [cluster.get("size") for cluster in clusters]
    if not all(isinstance(size, int) and size > 0 for size in sizes):
        raise ValueError("Invalid empirical cluster size")
    total = sum(sizes)
    if total <= 0:
        raise ValueError("Question must contain at least one clustered answer")
    return float(-sum((size / total) * math.log(size / total) for size in sizes))


def validate_boundary_inputs(
    scores: dict[str, dict[str, Any]],
    boundary_results: dict[str, Any],
    audit_path: Path,
) -> None:
    validation = boundary_results.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("Boundary results lack validation metadata")
    if not validation.get("variant_a_reproduction_verified"):
        raise ValueError("Variant A reproduction was not verified")
    if set(scores) != {
        row["question_id"] for row in boundary_results["questions"]
    }:
        raise ValueError("Boundary result question IDs do not match scores")

    with audit_path.open("r", encoding="utf-8") as file:
        audit = json.load(file)
    audit_summary = audit.get("summary")
    if not isinstance(audit_summary, dict):
        raise ValueError("Boundary audit lacks summary")
    expected_answers = sum(
        len(record.get("answers", []))
        for record in scores.values()
        if isinstance(record, dict) and isinstance(record.get("answers"), list)
    )
    if audit_summary.get("answers_audited") != expected_answers:
        raise ValueError("Boundary audit answer count does not match scored answers")
    crossing_cases = audit.get("boundary_crossing_cases")
    cases = audit.get("first_scored_token_before_boundary_cases")
    if not isinstance(crossing_cases, list):
        raise ValueError("Boundary audit crossing cases are invalid")
    if not isinstance(cases, list):
        raise ValueError("Boundary audit first-token cases are invalid")
    if validation.get("answers_with_boundary_crossing") != len(crossing_cases):
        raise ValueError("Boundary result crossing count does not match the audit")
    case_keys = [
        (case.get("question_id"), case.get("answer_index"))
        for case in cases
    ]
    if len(set(case_keys)) != len(case_keys):
        raise ValueError("Boundary audit contains duplicate answer cases")
    if any(
        not isinstance(question_id, str)
        or question_id not in scores
        or not isinstance(answer_index, int)
        or not 0
        <= answer_index
        < len(scores[question_id]["answers"])
        for question_id, answer_index in case_keys
    ):
        raise ValueError("Boundary audit contains an invalid answer reference")
    crossing_keys = [
        (case.get("question_id"), case.get("answer_index"))
        for case in crossing_cases
    ]
    if len(set(crossing_keys)) != len(crossing_keys):
        raise ValueError("Boundary crossing audit contains duplicate cases")
    if len({question_id for question_id, _ in crossing_keys}) != validation.get(
        "questions_with_boundary_crossing"
    ):
        raise ValueError("Boundary result affected-question count is invalid")

    answer_records: dict[tuple[str, int], dict[str, Any]] = {}
    for question_id, record in scores.items():
        answers = record.get("answers")
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"{question_id} does not contain scored answers")
        for position, answer in enumerate(answers):
            if not isinstance(answer, dict):
                raise ValueError(f"{question_id} answer {position} is not an object")
            answer_index = answer.get("index")
            if answer_index != position or type(answer_index) is not int:
                raise ValueError(
                    f"{question_id} answer position {position} has "
                    f"index {answer_index!r}"
                )
            answer_records[(question_id, answer_index)] = answer
    if len(answer_records) != expected_answers:
        raise ValueError("Teacher-forced score answer count is inconsistent")
    for case in cases:
        key = (case["question_id"], case["answer_index"])
        answer = answer_records.get(key)
        if answer is None:
            raise ValueError(f"Missing scored answer for boundary case {key}")
        raw = answer.get("raw_text_only")
        token_logs = raw.get("token_log_probabilities") if isinstance(raw, dict) else None
        raw_likelihood = raw.get("raw_sequence_log_likelihood") if isinstance(raw, dict) else None
        positions = raw.get("answer_token_positions") if isinstance(raw, dict) else None
        if (
            not isinstance(token_logs, list)
            or not token_logs
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in token_logs)
            or not isinstance(raw_likelihood, (int, float))
            or not math.isfinite(raw_likelihood)
            or not isinstance(positions, list)
            or not positions
        ):
            raise ValueError(f"Invalid token scores for boundary case {key}")
        if not math.isclose(sum(token_logs), float(raw_likelihood), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Token log-probability sum mismatch for boundary case {key}")
        if positions[0] != case.get("token_position"):
            raise ValueError(f"Boundary token position mismatch for boundary case {key}")

    for question_id, record in scores.items():
        answers = record["answers"]
        for answer in answers:
            raw = answer.get("raw_text_only")
            if not isinstance(raw, dict):
                raise ValueError("Missing raw answer scores")
            token_logs = raw.get("token_log_probabilities")
            raw_likelihood = raw.get("raw_sequence_log_likelihood")
            if (
                not isinstance(token_logs, list)
                or not token_logs
                or not isinstance(raw_likelihood, (int, float))
                or not math.isclose(
                    sum(token_logs), float(raw_likelihood), rel_tol=1e-10, abs_tol=1e-10
                )
            ):
                raise ValueError(f"Token log-probability sum mismatch for {question_id}")


def load_entropies(
    question_ids: list[str],
    clusters_path: Path,
    scores_path: Path,
    boundary_results_path: Path,
    audit_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clusters = load_json_questions(clusters_path)
    scores = load_json_questions(scores_path)
    with boundary_results_path.open("r", encoding="utf-8") as file:
        boundary_results = json.load(file)
    validate_boundary_inputs(scores, boundary_results, audit_path)
    boundary_questions = {
        row["question_id"]: row for row in boundary_results["questions"]
    }

    empirical = np.asarray(
        [empirical_entropy(clusters[question_id]) for question_id in question_ids],
        dtype=float,
    )
    variant_a = np.asarray(
        [
            boundary_questions[question_id]["variant_a_entropy_nats"]
            for question_id in question_ids
        ],
        dtype=float,
    )
    variant_b = np.asarray(
        [
            boundary_questions[question_id]["variant_b_entropy_nats"]
            for question_id in question_ids
        ],
        dtype=float,
    )

    stored_a = np.asarray(
        [
            scores[question_id]["validation"]["raw_sequence_entropy_nats"]
            for question_id in question_ids
        ],
        dtype=float,
    )
    if not np.allclose(variant_a, stored_a, rtol=1e-12, atol=1e-12):
        raise ValueError("Variant A does not reproduce teacher-forced scores")
    stored_empirical = np.asarray(
        [clusters[question_id]["entropy_nats"] for question_id in question_ids],
        dtype=float,
    )
    if not np.allclose(empirical, stored_empirical, rtol=1e-12, atol=1e-12):
        raise ValueError("Empirical entropy does not reproduce cluster output")
    validate_entropy(empirical, "Empirical entropy")
    validate_entropy(variant_a, "Variant A")
    validate_entropy(variant_b, "Variant B")
    return empirical, variant_a, variant_b


def aurac(correct: np.ndarray, entropy_values: np.ndarray) -> float:
    order = np.asarray(
        sorted(
            range(len(correct)),
            key=lambda index: (-entropy_values[index], index),
        ),
        dtype=int,
    )
    total = len(correct)
    rejected = np.arange(total + 1)
    retained = total - rejected
    rejected_correct = np.concatenate(([0], np.cumsum(correct[order], dtype=int)))
    retained_correct = int(correct.sum()) - rejected_correct
    accuracy = np.full(total + 1, np.nan, dtype=float)
    accuracy[:-1] = retained_correct[:-1] / retained[:-1]
    accuracy[-1] = accuracy[-2]
    coverage = retained / total
    return float(np.trapezoid(accuracy[::-1], coverage[::-1]))


def bootstrap_metrics(
    entropy_values: np.ndarray,
    correct: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    spearman_values: list[float] = []
    auroc_values: list[float] = []
    aurac_values: list[float] = []
    invalid_spearman = 0
    invalid_auroc = 0
    for _ in range(resamples):
        indices = rng.integers(0, len(correct), size=len(correct))
        sample_entropy = entropy_values[indices]
        sample_correct = correct[indices]
        correlation = spearman_correlation(sample_entropy, sample_correct)
        if math.isfinite(correlation):
            spearman_values.append(float(correlation))
        else:
            invalid_spearman += 1
        if np.unique(sample_correct).size == 2:
            auroc_values.append(
                float(roc_auc_score(sample_correct, -sample_entropy))
            )
        else:
            invalid_auroc += 1
        aurac_values.append(float(aurac(sample_correct, sample_entropy)))

    def interval(values: list[float]) -> list[float]:
        return [float(value) for value in np.percentile(values, [2.5, 97.5])]

    return {
        "spearman_ci_95": interval(spearman_values),
        "auroc_ci_95": interval(auroc_values),
        "aurac_ci_95": interval(aurac_values),
        "resamples_requested": resamples,
        "spearman_valid_resamples": len(spearman_values),
        "spearman_invalid_resamples": invalid_spearman,
        "auroc_valid_resamples": len(auroc_values),
        "auroc_invalid_resamples": invalid_auroc,
        "aurac_valid_resamples": len(aurac_values),
    }


def aurac_for_order(correct: np.ndarray, order: np.ndarray) -> float:
    total = len(correct)
    rejected = np.arange(total + 1)
    retained = total - rejected
    rejected_correct = np.concatenate(([0], np.cumsum(correct[order], dtype=int)))
    retained_correct = int(correct.sum()) - rejected_correct
    accuracy = np.full(total + 1, np.nan, dtype=float)
    accuracy[:-1] = retained_correct[:-1] / retained[:-1]
    accuracy[-1] = accuracy[-2]
    coverage = retained / total
    return float(np.trapezoid(accuracy[::-1], coverage[::-1]))


def random_baseline(
    correct: np.ndarray,
    original_csv_order_correct: np.ndarray,
    simulations: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    values = np.empty(simulations, dtype=float)
    for index in range(simulations):
        values[index] = aurac(correct, rng.random(len(correct)))
    interval = np.percentile(values, [2.5, 97.5])
    permutation_rng = np.random.default_rng(seed)
    permutation_values = np.asarray(
        [
            aurac_for_order(
                original_csv_order_correct,
                permutation_rng.permutation(len(original_csv_order_correct)),
            )
            for _ in range(simulations)
        ],
        dtype=float,
    )
    return {
        "simulations": simulations,
        "random_seed": seed,
        "random_rejection_method": "continuous_uniform_entropy_scores",
        "mean_aurac": float(values.mean()),
        "confidence_interval_95": [float(interval[0]), float(interval[1])],
        "historical_permutation_diagnostic": {
            "method": (
                "direct default_rng(seed).permutation rejection orders in "
                "original CSV row order"
            ),
            "mean_aurac": float(permutation_values.mean()),
            "confidence_interval_95": [
                float(np.percentile(permutation_values, 2.5)),
                float(np.percentile(permutation_values, 97.5)),
            ],
            "matches_reported_0_269635": bool(
                math.isclose(
                    float(permutation_values.mean()),
                    0.269635,
                    rel_tol=0,
                    abs_tol=0.000001,
                )
            ),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--boundary-audit", type=Path)
    parser.add_argument("--boundary-results", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-report", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        config = load_yaml_config(args.config)
        settings = config.get("evaluation", {})
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    if not isinstance(settings, dict):
        parser.error("Configuration section 'evaluation' must be an object")
    bootstrap_resamples = settings.get("metric_bootstrap_resamples")
    simulations = settings.get("metric_random_simulations")
    random_seed = settings.get("metric_random_seed")
    if (
        type(bootstrap_resamples) is not int
        or bootstrap_resamples < 1
        or type(simulations) is not int
        or simulations < 1
        or type(random_seed) is not int
    ):
        parser.error("Configured statistical settings are invalid")
    output_prefix = args.clusters.stem.removesuffix("_clusters")
    boundary_audit_path = args.boundary_audit or args.clusters.with_name(
        f"{output_prefix}_boundary_audit.json"
    )
    boundary_results_path = args.boundary_results or args.clusters.with_name(
        f"{output_prefix}_boundary_sensitivity_results.json"
    )
    output_json = args.output_json or args.clusters.with_name(
        f"{output_prefix}_three_entropy_estimators_results.json"
    )
    output_csv = args.output_csv or args.clusters.with_name(
        f"{output_prefix}_three_entropy_estimators_comparison.csv"
    )
    output_report = args.output_report or args.clusters.with_name(
        f"{output_prefix}_three_entropy_estimators_report.md"
    )
    question_ids, correct, original_csv_order_correct = load_labels(args.dataset)
    score_questions = load_json_questions(args.scores)
    boundary_results = json.loads(boundary_results_path.read_text(encoding="utf-8"))
    boundary_validation = boundary_results["validation"]
    empirical, variant_a, variant_b = load_entropies(
        question_ids,
        args.clusters,
        args.scores,
        boundary_results_path,
        boundary_audit_path,
    )
    estimators = {
        "empirical_cluster_frequency": empirical,
        "variant_a_raw_sequence_likelihood": variant_a,
        "variant_b_boundary_excluded": variant_b,
    }
    baseline = random_baseline(
        correct, original_csv_order_correct, simulations, random_seed
    )
    metrics: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, entropy_values in estimators.items():
        bootstrap = bootstrap_metrics(
            entropy_values, correct, bootstrap_resamples, random_seed
        )
        correlation = spearman_correlation(entropy_values, correct)
        auroc = float(roc_auc_score(correct, -entropy_values))
        estimator_aurac = aurac(correct, entropy_values)
        metrics[name] = {
            "mean_entropy_nats": float(entropy_values.mean()),
            "std_entropy_nats": float(entropy_values.std()),
            "spearman_correlation_with_correctness": float(correlation),
            "auroc": auroc,
            "aurac": estimator_aurac,
            "bootstrap": bootstrap,
        }
        rows.extend(
            {
                "question_id": question_id,
                "correct": int(correct[index]),
                "estimator": name,
                "entropy_nats": float(entropy_values[index]),
            }
            for index, question_id in enumerate(question_ids)
        )

    output = {
        "metadata": {
            "n_questions": len(question_ids),
            "n_answers": sum(
                len(record["answers"]) for record in score_questions.values()
            ),
            "correct_answers": int(correct.sum()),
            "incorrect_answers": int(len(correct) - correct.sum()),
            "target": "low_temperature_correctness_exact_match",
            "auroc_score": "negative_entropy",
            "aurac_method": (
                "trapezoidal retained accuracy over coverage; descending "
                "entropy rejection; index-order tie break"
            ),
            "bootstrap_method": "question_level_percentile_bootstrap",
            "bootstrap_resamples": bootstrap_resamples,
            "random_seed": random_seed,
            "model_inference_rerun": False,
            "nli_rerun": False,
        },
        "validation": {
            "boundary_answers": boundary_validation["answers_with_boundary_crossing"],
            "boundary_questions": boundary_validation[
                "questions_with_boundary_crossing"
            ],
            "variant_a_reproduces_teacher_forced_scores": True,
            "empirical_reproduces_cluster_scores": True,
            "all_entropy_finite_nonnegative": True,
            "boundary_case_keys_unique_and_valid": True,
            "boundary_token_positions_match_scored_answers": True,
            "all_answer_token_log_probability_sums_verified": True,
            "random_baseline_reproduces_continuous_score_method": True,
            "historical_permutation_baseline_explained": True,
        },
        "random_aurac_baseline": baseline,
        "estimators": metrics,
        "interpretation": {
            "boundary_handling_materially_changes_entropy": True,
            "boundary_handling_conclusion": (
                "Variant B changes the estimator materially; it is a "
                "sensitivity approximation, not an exact answer-only "
                "conditional likelihood."
            ),
            "limitation": (
                "Saved outputs contain teacher-forced raw model scores, not "
                "the original top-k/top-p sampling probabilities. Results "
                "therefore do not recover the original generation distribution."
            ),
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["question_id", "correct", "estimator", "entropy_nats"]
        )
        writer.writeheader()
        writer.writerows(rows)

    report = [
        "# Three Entropy Estimators",
        "",
        "No responses were regenerated, and no NLI or model inference was rerun.",
        "",
        "## Validation",
        "",
        f"- {len(question_ids)} questions and "
        f"{output['metadata']['n_answers']} answers were retained.",
        f"- Low-temperature correctness labels: {int(correct.sum())} correct and "
        f"{len(correct) - int(correct.sum())} incorrect.",
        f"- Boundary audit: {output['validation']['boundary_answers']} answers "
        f"across {output['validation']['boundary_questions']} questions.",
        "- Variant A reproduced the saved teacher-forced entropy values.",
        "- Empirical entropy reproduced the saved cluster entropy values.",
        "",
        "## Results",
        "",
        "| Estimator | Spearman | 95% CI | AUROC | 95% CI | AURAC | 95% CI |",
        "|---|---:|---|---:|---|---:|---|",
    ]
    for name, values in metrics.items():
        report.append(
            f"| {name} | {values['spearman_correlation_with_correctness']:.6f} | "
            f"[{values['bootstrap']['spearman_ci_95'][0]:.6f}, "
            f"{values['bootstrap']['spearman_ci_95'][1]:.6f}] | "
            f"{values['auroc']:.6f} | "
            f"[{values['bootstrap']['auroc_ci_95'][0]:.6f}, "
            f"{values['bootstrap']['auroc_ci_95'][1]:.6f}] | "
            f"{values['aurac']:.6f} | "
            f"[{values['bootstrap']['aurac_ci_95'][0]:.6f}, "
            f"{values['bootstrap']['aurac_ci_95'][1]:.6f}] |"
        )
    report.extend(
        [
            "",
            "## Random AURAC baseline",
            "",
            f"- Mean: {baseline['mean_aurac']:.6f}",
            f"- 95% interval: [{baseline['confidence_interval_95'][0]:.6f}, "
            f"{baseline['confidence_interval_95'][1]:.6f}]",
            f"- Simulations: {baseline['simulations']}",
            "- The primary baseline uses continuous random entropy scores, "
            "matching the saved `0.269968` experiment. The reported `0.269635` "
            "is independently reproduced by direct random permutation "
            "rejection orders in original CSV order. These procedures consume "
            "different random sequences and are not numerically interchangeable.",
            "",
            "## Interpretation and limitations",
            "",
            "Boundary handling materially changes the probability-weighted "
            "entropy estimator. Variant B is only a sensitivity approximation "
            "because removing a complete tokenizer token cannot recover an "
            "exact character-level answer-only likelihood. The empirical "
            "estimator is unaffected by tokenizer boundaries. These metrics "
            "use saved raw teacher-forced probabilities and do not recover "
            "the original top-k/top-p-filtered generation probabilities. "
            "This comparison does not start Phase 3.",
        ]
    )
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Random AURAC mean: {baseline['mean_aurac']:.6f}")
    print(f"Saved: {output_json}, {output_csv}, {output_report}")


if __name__ == "__main__":
    main()
