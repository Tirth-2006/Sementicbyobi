"""Evaluate entropy-based selective answering with a rejection-accuracy curve."""
import csv
import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from uncertainty.evaluation.selective_prediction import rejection_curve
from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config

REQUIRED_COLUMNS = {"question_id", "entropy_nats", "correct"}
CURVE_FIELDS = [
    "rejection_rate_percent",
    "coverage",
    "retained_count",
    "rejected_count",
    "retained_accuracy",
    "accuracy_for_aurac",
]


def load_observations(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load and validate one entropy and correctness observation per question."""
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"CSV must contain columns: {sorted(REQUIRED_COLUMNS)}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError("CSV must contain at least one observation")

    question_ids: list[str] = []
    entropy_values: list[float] = []
    correct_values: list[int] = []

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
            raise ValueError(f"Row {row_number} has a non-numeric entropy") from error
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

    correct = np.asarray(correct_values, dtype=int)
    if np.unique(correct).size != 2:
        raise ValueError("Both correctness classes must be present")

    return question_ids, np.asarray(entropy_values, dtype=float), correct


def make_curve_rows(
    coverage: np.ndarray,
    displayed_accuracy: np.ndarray,
    integration_accuracy: np.ndarray,
) -> list[dict[str, Any]]:
    """Format the 0%-through-100% rejection curve for CSV output."""
    total_questions = len(coverage) - 1
    rows: list[dict[str, Any]] = []
    for rejected_count, (coverage_value, accuracy, integration_value) in enumerate(
        zip(coverage, displayed_accuracy, integration_accuracy)
    ):
        retained_count = total_questions - rejected_count
        rows.append(
            {
                "rejection_rate_percent": rejected_count,
                "coverage": float(coverage_value),
                "retained_count": retained_count,
                "rejected_count": rejected_count,
                "retained_accuracy": (
                    "" if np.isnan(accuracy) else float(accuracy)
                ),
                "accuracy_for_aurac": float(integration_value),
            }
        )
    return rows


def random_baseline_auracs(
    correct: np.ndarray, simulations: int, seed: int
) -> np.ndarray:
    """Simulate random rejection orders using the same curve convention."""
    rng = np.random.default_rng(seed)
    auracs = np.empty(simulations, dtype=float)
    for simulation_index in range(simulations):
        rejection_order = rng.permutation(len(correct))
        _, _, _, auracs[simulation_index] = rejection_curve(
            correct, rejection_order
        )
    return auracs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--curve", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        config = load_yaml_config(args.config)
        settings = config.get("evaluation", {})
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    if not isinstance(settings, dict):
        parser.error("Configuration section 'evaluation' must be an object")
    simulations = settings.get("metric_random_simulations")
    random_seed = settings.get("metric_random_seed")
    if type(simulations) is not int or simulations < 1 or type(random_seed) is not int:
        parser.error("Configured simulation count and seed must be positive integers")
    base_name = args.input.stem.removesuffix("_auroc_dataset")
    results_path = args.results or args.input.with_name(
        f"{base_name}_aurac_results.json"
    )
    curve_path = args.curve or args.input.with_name(f"{base_name}_aurac_curve.csv")
    question_ids, entropy, correct = load_observations(args.input)

    # Highest entropy is rejected first. Exact ties use question ID ascending.
    entropy_rejection_order = np.asarray(
        sorted(
            range(len(question_ids)),
            key=lambda index: (-entropy[index], question_ids[index]),
        ),
        dtype=int,
    )
    coverage, displayed_accuracy, integration_accuracy, aurac = rejection_curve(
        correct, entropy_rejection_order
    )
    curve_rows = make_curve_rows(
        coverage, displayed_accuracy, integration_accuracy
    )

    random_auracs = random_baseline_auracs(correct, simulations, random_seed)
    random_interval = np.percentile(random_auracs, [2.5, 97.5])
    random_mean = float(random_auracs.mean())
    initial_accuracy = float(correct.mean())

    results = {
        "input_csv": str(args.input),
        "curve_csv": str(curve_path),
        "n_questions": len(correct),
        "correct_answers": int(correct.sum()),
        "incorrect_answers": int(len(correct) - correct.sum()),
        "initial_accuracy": initial_accuracy,
        "entropy_rejection_order": {
            "direction": "descending_entropy",
            "ties": "question_id_ascending",
        },
        "curve": {
            "rejection_rates_percent": {"start": 0, "stop": 100, "step": 1},
            "x_axis": "coverage_fraction_retained",
            "y_axis": "accuracy_among_retained_answers",
            "zero_coverage": {
                "retained_accuracy": None,
                "integration_convention": (
                    "right_continuous_extension_using_accuracy_at_one_percent_coverage"
                ),
            },
        },
        "aurac": {
            "value": aurac,
            "method": "trapezoidal_integral_of_accuracy_over_coverage",
            "normalization": (
                "none; coverage is a fraction from 0 to 1, so the integral is "
                "already on the AURAC scale"
            ),
        },
        "random_rejection_baseline": {
            "simulations": simulations,
            "random_seed": random_seed,
            "mean_aurac": random_mean,
            "confidence_interval_95_percentile": [
                float(random_interval[0]),
                float(random_interval[1]),
            ],
            "entropy_minus_random_mean": aurac - random_mean,
        },
    }

    # Every validation step occurs before either output is written.
    results_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    with curve_path.open("w", encoding="utf-8", newline="") as curve_file:
        writer = csv.DictWriter(curve_file, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(curve_rows)
    with results_path.open("w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)
        results_file.write("\n")

    print(f"Total questions: {len(correct)}")
    print(f"Initial accuracy: {initial_accuracy:.6f}")
    print(f"AURAC: {aurac:.6f}")
    print(f"Mean random-baseline AURAC: {random_mean:.6f}")
    print(
        "95% random-baseline interval: "
        f"[{random_interval[0]:.6f}, {random_interval[1]:.6f}]"
    )
    print(f"Entropy minus random-baseline AURAC: {aurac - random_mean:.6f}")
    print(f"Results file: {results_path}")
    print(f"Curve file: {curve_path}")


if __name__ == "__main__":
    main()
