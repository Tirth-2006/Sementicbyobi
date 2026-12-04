"""Validate AURAC, significance, and NLI-threshold sensitivity."""
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config


def load_dataset(path: Path) -> dict[str, tuple[float, int]]:
    """Load entropy and low-temperature correctness by question ID."""
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        rows = list(csv.DictReader(input_file))

    if not rows:
        raise ValueError("AUROC dataset must contain at least one row")

    observations: dict[str, tuple[float, int]] = {}
    for row in rows:
        question_id = row.get("question_id")
        entropy_text = row.get("entropy_nats")
        correct_text = row.get("correct")
        if not question_id or not entropy_text or correct_text not in {"0", "1"}:
            raise ValueError("AUROC dataset contains an invalid row")
        entropy = float(entropy_text)
        if not math.isfinite(entropy) or entropy < 0:
            raise ValueError(f"Invalid entropy for {question_id!r}")
        if question_id in observations:
            raise ValueError(f"Duplicate question ID: {question_id!r}")
        observations[question_id] = (entropy, int(correct_text))
    return observations


def load_clusters(path: Path) -> dict[str, dict[str, Any]]:
    """Load the saved pairwise NLI comparisons."""
    with path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    questions = data.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Clustering JSON must contain a non-empty questions object")
    return questions


def threshold_clusters(
    record: dict[str, Any],
    threshold: float,
) -> list[list[int]]:
    """Rebuild greedy complete-linkage clusters from saved NLI scores."""
    responses = record.get("responses")
    comparisons = record.get("pairwise_comparisons")
    if not isinstance(responses, list) or not isinstance(comparisons, list):
        raise ValueError("Cluster record is missing responses or comparisons")

    mutual_by_pair: dict[tuple[int, int], bool] = {}
    for comparison in comparisons:
        first, second = comparison["answer_indices"]
        a_to_b = comparison["a_to_b"]
        b_to_a = comparison["b_to_a"]
        mutual_by_pair[(first, second)] = (
            a_to_b["label"].lower() == "entailment"
            and b_to_a["label"].lower() == "entailment"
            and a_to_b["score"] >= threshold
            and b_to_a["score"] >= threshold
        )

    clusters: list[list[int]] = []
    for answer_index in range(len(responses)):
        for cluster in clusters:
            if all(
                mutual_by_pair[(min(answer_index, existing), max(answer_index, existing))]
                for existing in cluster
            ):
                cluster.append(answer_index)
                break
        else:
            clusters.append([answer_index])
    return clusters


def entropy(clusters: list[list[int]]) -> float:
    """Calculate empirical cluster-frequency Shannon entropy in nats."""
    cluster_sizes = sorted(len(cluster) for cluster in clusters)
    total = sum(cluster_sizes)
    if total <= 0:
        raise ValueError("Cannot calculate entropy for no responses")
    return float(
        -sum(
            (size / total) * math.log(size / total)
            for size in cluster_sizes
        )
    )


def aurac(correct: np.ndarray, entropy_values: np.ndarray) -> float:
    """Calculate the finite-sample trapezoidal accuracy-over-coverage area."""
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


def bootstrap_aurac(
    correct: np.ndarray,
    entropy_values: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[float, float, int]:
    """Estimate a percentile question-level bootstrap interval for AURAC."""
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=float)
    for sample_index in range(resamples):
        indices = rng.integers(0, len(correct), size=len(correct))
        estimates[sample_index] = aurac(
            correct[indices], entropy_values[indices]
        )
    interval = np.percentile(estimates, [2.5, 97.5])
    return float(interval[0]), float(interval[1]), len(estimates)


def random_auracs(
    correct: np.ndarray, simulations: int, seed: int
) -> np.ndarray:
    """Generate the null distribution from random rejection orders."""
    rng = np.random.default_rng(seed)
    values = np.empty(simulations, dtype=float)
    for index in range(simulations):
        random_entropy = rng.random(len(correct))
        values[index] = aurac(correct, random_entropy)
    return values


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--aurac-results", type=Path)
    parser.add_argument("--auroc-results", type=Path)
    parser.add_argument("--output", type=Path)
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
    thresholds = settings.get("nli_threshold_sensitivity")
    if (
        type(bootstrap_resamples) is not int
        or bootstrap_resamples < 1
        or type(simulations) is not int
        or simulations < 1
        or type(random_seed) is not int
        or not isinstance(thresholds, list)
        or not thresholds
        or any(not isinstance(value, (int, float)) for value in thresholds)
    ):
        parser.error("Configured statistical settings are invalid")
    dataset_prefix = args.dataset.stem.removesuffix("_auroc_dataset")
    aurac_results_path = args.aurac_results or args.dataset.with_name(
        f"{dataset_prefix}_aurac_results.json"
    )
    auroc_results_path = args.auroc_results or args.dataset.with_name(
        f"{dataset_prefix}_auroc_results.json"
    )
    output_path = args.output or args.dataset.with_name(
        f"{dataset_prefix}_selective_validation.json"
    )
    observations = load_dataset(args.dataset)
    cluster_records = load_clusters(args.clusters)
    if set(observations) != set(cluster_records):
        raise ValueError("AUROC and clustering question IDs do not match")

    question_ids = sorted(observations)
    baseline_entropy = np.asarray(
        [observations[question_id][0] for question_id in question_ids],
        dtype=float,
    )
    correct = np.asarray(
        [observations[question_id][1] for question_id in question_ids],
        dtype=int,
    )

    stored_results = json.loads(aurac_results_path.read_text(encoding="utf-8"))
    stored_aurac = float(stored_results["aurac"]["value"])
    recomputed_aurac = aurac(correct, baseline_entropy)
    stored_auroc = float(
        json.loads(
            auroc_results_path.read_text(encoding="utf-8")
        )["auroc"]
    )
    ci_low, ci_high, valid_bootstrap = bootstrap_aurac(
        correct, baseline_entropy, bootstrap_resamples, random_seed
    )

    random_values = random_auracs(correct, simulations, random_seed)
    random_interval = np.percentile(random_values, [2.5, 97.5])
    random_p_value = float(
        (1 + np.count_nonzero(random_values >= recomputed_aurac))
        / (len(random_values) + 1)
    )

    sensitivity: list[dict[str, Any]] = []
    for threshold in thresholds:
        threshold_entropy = np.asarray(
            [
                entropy(threshold_clusters(cluster_records[question_id], threshold))
                for question_id in question_ids
            ],
            dtype=float,
        )
        sensitivity.append(
            {
                "threshold": threshold,
                "mean_entropy_nats": float(threshold_entropy.mean()),
                "auroc": float(roc_auc_score(correct, -threshold_entropy)),
                "aurac": aurac(correct, threshold_entropy),
            }
        )

    results = {
        "n_questions": len(correct),
        "correct_answers": int(correct.sum()),
        "baseline": {
            "stored_aurac": stored_aurac,
            "recomputed_aurac": recomputed_aurac,
            "absolute_difference": abs(stored_aurac - recomputed_aurac),
            "stored_auroc": stored_auroc,
            "canonical_threshold_0_5_auroc": sensitivity[1]["auroc"],
            "auroc_difference_from_float_tie_artifacts": (
                sensitivity[1]["auroc"] - stored_auroc
            ),
            "method": (
                "trapezoidal integral of retained-answer accuracy over coverage; "
                "zero-coverage endpoint equals one-retained-answer accuracy"
            ),
        },
        "aurac_bootstrap": {
            "method": "question_level_percentile_bootstrap",
            "resamples": valid_bootstrap,
            "random_seed": random_seed,
            "confidence_interval_95": [ci_low, ci_high],
        },
        "random_rejection_test": {
            "method": "one_sided_monte_carlo_randomization_test",
            "simulations": simulations,
            "random_seed": random_seed,
            "null_mean_aurac": float(random_values.mean()),
            "null_confidence_interval_95": [
                float(random_interval[0]),
                float(random_interval[1]),
            ],
            "observed_minus_null_mean": float(
                recomputed_aurac - random_values.mean()
            ),
            "p_value_greater_or_equal": random_p_value,
        },
        "nli_threshold_sensitivity": sensitivity,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Recomputed AURAC: {recomputed_aurac:.6f}")
    print(f"AURAC 95% bootstrap CI: [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"Randomization p-value: {random_p_value:.6f}")
    for result in sensitivity:
        print(
            f"Threshold {result['threshold']:.1f}: "
            f"AUROC={result['auroc']:.6f}, AURAC={result['aurac']:.6f}"
        )
    print(f"Saved validation results to: {output_path}")


if __name__ == "__main__":
    main()
