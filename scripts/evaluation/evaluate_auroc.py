"""Evaluate semantic entropy as a predictor of low-temperature correctness."""
import csv
import argparse
import json
import math
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config

REQUIRED_COLUMNS = {"question_id", "entropy_nats", "correct"}


def load_observations(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load and validate entropy and correctness at the question level."""
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV must contain columns: {sorted(REQUIRED_COLUMNS)}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError("CSV must contain at least one observation")

    question_ids: List[str] = []
    entropy_values: List[float] = []
    correct_values: List[int] = []

    for row_number, row in enumerate(rows, start=2):
        question_id = row.get("question_id")
        entropy_text = row.get("entropy_nats")
        correct_text = row.get("correct")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"Row {row_number} is missing question_id")
        if not isinstance(entropy_text, str) or not entropy_text.strip():
            raise ValueError(f"Row {row_number} is missing entropy_nats")
        if not isinstance(correct_text, str) or not correct_text.strip():
            raise ValueError(f"Row {row_number} is missing correct")

        try:
            entropy = float(entropy_text)
        except ValueError as error:
            raise ValueError(f"Row {row_number} has a non-numeric entropy value") from error
        if not math.isfinite(entropy) or entropy < 0:
            raise ValueError(
                f"Row {row_number} has entropy that is not finite and non-negative"
            )

        if correct_text.strip() not in {"0", "1"}:
            raise ValueError(f"Row {row_number} has correctness outside {{0, 1}}")

        question_ids.append(question_id)
        entropy_values.append(entropy)
        correct_values.append(int(correct_text))

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Question IDs must be unique")

    targets = np.asarray(correct_values, dtype=int)
    if np.unique(targets).size != 2:
        raise ValueError("Both correctness classes must be present")

    return np.asarray(entropy_values, dtype=float), targets


def bootstrap_auroc(
    targets: np.ndarray,
    scores: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> Tuple[List[float], int, int]:
    """Calculate a percentile bootstrap interval from question-level resamples."""
    rng = np.random.default_rng(seed)
    estimates: List[float] = []
    invalid_resamples = 0

    for _ in range(resamples):
        indices = rng.integers(0, len(targets), size=len(targets))
        bootstrap_targets = targets[indices]
        if np.unique(bootstrap_targets).size != 2:
            invalid_resamples += 1
            continue
        estimates.append(
            float(roc_auc_score(bootstrap_targets, scores[indices]))
        )

    valid_resamples = len(estimates)
    if valid_resamples == 0:
        raise RuntimeError("No bootstrap samples contained both correctness classes")

    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return [float(lower), float(upper)], valid_resamples, invalid_resamples


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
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
    random_seed = settings.get("metric_random_seed")
    if (
        type(bootstrap_resamples) is not int
        or bootstrap_resamples < 1
        or type(random_seed) is not int
    ):
        parser.error("Configured bootstrap count and seed must be positive integers")
    output_path = args.output or args.input.with_name(
        f"{args.input.stem.removesuffix('_auroc_dataset')}_auroc_results.json"
    )
    entropy, correct = load_observations(args.input)
    scores = -entropy
    auroc = float(roc_auc_score(correct, scores))
    confidence_interval, valid_resamples, invalid_resamples = bootstrap_auroc(
        correct,
        scores,
        resamples=bootstrap_resamples,
        seed=random_seed,
    )

    correct_count = int(correct.sum())
    results: dict[str, Any] = {
        "input_csv": str(args.input),
        "n_questions": len(correct),
        "correct_answers": correct_count,
        "incorrect_answers": len(correct) - correct_count,
        "predictor": "negative_entropy_nats",
        "target": "correct",
        "auroc": auroc,
        "bootstrap": {
            "method": "question_level_percentile_bootstrap",
            "resamples_requested": bootstrap_resamples,
            "random_seed": random_seed,
            "confidence_interval_95": confidence_interval,
            "valid_resamples": valid_resamples,
            "invalid_resamples": invalid_resamples,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
        output_file.write("\n")

    print(f"Total questions: {len(correct)}")
    print(f"Correct answers: {correct_count}")
    print(f"Incorrect answers: {len(correct) - correct_count}")
    print(f"AUROC: {auroc:.6f}")
    print(
        "95% bootstrap confidence interval: "
        f"[{confidence_interval[0]:.6f}, {confidence_interval[1]:.6f}]"
    )
    print(f"Valid bootstrap resamples: {valid_resamples}")
    print(f"Invalid bootstrap resamples: {invalid_resamples}")
    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()
