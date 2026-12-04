"""Evaluate hidden-state representations for question-level correctness prediction."""
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from uncertainty.evaluation.metrics import metric_values
from uncertainty.evaluation.predictive_probes import nested_oof as _nested_oof
from uncertainty.config import DEFAULT_CONFIG_PATH, load_yaml_config

EXPECTED_POOLING = ("first", "last", "mean", "max")
OUTER_FOLDS = 5
INNER_FOLDS = 5
OUTER_REPEATS = 5
REGULARIZATION_GRID = (0.1, 1.0)
CLASSIFICATION_THRESHOLD = 0.5


def load_evaluation_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the shared evaluation section for related probe scripts."""
    config = load_yaml_config(config_path)
    settings = config.get("evaluation")
    if not isinstance(settings, dict):
        raise ValueError("Configuration section 'evaluation' must be an object")
    return settings


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def finite_array(values: np.ndarray, name: str) -> None:
    if values.ndim == 0:
        if not np.isfinite(values):
            raise ValueError(f"{name} contains non-finite values")
        return
    for start in range(0, values.shape[0], 64):
        if not np.isfinite(values[start : start + 64]).all():
            raise ValueError(f"{name} contains non-finite values")


def load_inputs(
    hidden_features_path: Path,
    hidden_metadata_path: Path,
    correctness_path: Path,
    token_entropy_path: Path,
    semantic_entropy_path: Path,
    minimum_class_count: int = OUTER_FOLDS * INNER_FOLDS,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    metadata = load_json(hidden_metadata_path)
    question_count = metadata.get("num_questions")
    if type(question_count) is not int or question_count < 1:
        raise ValueError("Hidden-state metadata question count is invalid")
    hidden_indices = metadata.get("num_hidden_state_indices")
    hidden_size = metadata.get("hidden_size")
    if type(hidden_indices) is not int or hidden_indices < 1:
        raise ValueError("Hidden-state metadata index count is invalid")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("Hidden-state metadata dimension is invalid")
    if tuple(metadata.get("pooling_strategies", ())) != EXPECTED_POOLING:
        raise ValueError("Hidden-state pooling labels are invalid")

    if hidden_features_path.suffix == ".npz":
        with np.load(hidden_features_path, allow_pickle=False) as data:
            features = data["features"]
            question_ids = data["question_id"].astype(str)
            saved_correct = data["correct"]
    elif hidden_features_path.suffix == ".npy":
        features = np.load(
            hidden_features_path, mmap_mode="r", allow_pickle=False
        )
        sidecar_dir = hidden_features_path.parent
        question_ids = np.load(
            sidecar_dir / "question_ids.npy", allow_pickle=False
        ).astype(str)
        saved_correct = np.load(
            sidecar_dir / "question_correct.npy", allow_pickle=False
        )
    else:
        raise ValueError("Hidden features must be stored as .npz or .npy")
    expected_shape = (
        question_count,
        hidden_indices,
        len(EXPECTED_POOLING),
        hidden_size,
    )
    if features.shape != expected_shape:
        raise ValueError(f"Unexpected hidden-state shape: {features.shape}")
    if features.dtype != np.float32:
        raise ValueError(f"Expected float32 hidden-state features, got {features.dtype}")
    if question_ids.shape != (question_count,):
        raise ValueError("Hidden-state question IDs have the wrong shape")
    if len(set(question_ids.tolist())) != question_count:
        raise ValueError("Hidden-state question IDs are not unique")
    if saved_correct.shape != (question_count,):
        raise ValueError("Hidden-state correctness labels have the wrong shape")
    finite_array(features, "Hidden-state features")

    correctness = load_json(correctness_path).get("questions")
    if not isinstance(correctness, list) or len(correctness) != question_count:
        raise ValueError("Correctness artifact question count does not match")
    correctness_by_id: dict[str, int] = {}
    for item in correctness:
        if not isinstance(item, dict):
            raise ValueError("Invalid correctness record")
        question_id = item.get("question_id")
        correct = item.get("correct")
        if (
            not isinstance(question_id, str)
            or question_id in correctness_by_id
            or type(correct) is not int
            or correct not in (0, 1)
        ):
            raise ValueError("Correctness records must have unique binary labels")
        correctness_by_id[question_id] = correct

    with token_entropy_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        token_rows = list(csv.DictReader(file))
    token_by_id: dict[str, tuple[float, int]] = {}
    for row in token_rows:
        question_id = row.get("question_id")
        value = row.get("mean_token_entropy")
        correct_text = row.get("correct")
        if (
            not isinstance(question_id, str)
            or question_id in token_by_id
            or not isinstance(value, str)
            or correct_text not in {"0", "1"}
        ):
            raise ValueError("Invalid token entropy CSV record")
        entropy = float(value)
        if not math.isfinite(entropy) or entropy < 0:
            raise ValueError(f"Invalid token entropy for {question_id}")
        token_by_id[question_id] = (entropy, int(correct_text))

    semantic_questions = load_json(semantic_entropy_path).get("questions")
    if not isinstance(semantic_questions, dict):
        raise ValueError("Semantic entropy artifact has no question mapping")
    semantic_by_id: dict[str, float] = {}
    for question_id, item in semantic_questions.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid semantic entropy record for {question_id}")
        value = item.get("entropy_nats")
        if not isinstance(value, (int, float)):
            raise ValueError(f"Invalid semantic entropy for {question_id}")
        entropy = float(value)
        if not math.isfinite(entropy) or entropy < 0:
            raise ValueError(f"Invalid semantic entropy for {question_id}")
        semantic_by_id[question_id] = entropy

    hidden_ids = set(question_ids.tolist())
    if (
        hidden_ids
        != set(correctness_by_id)
        or hidden_ids != set(token_by_id)
        or hidden_ids != set(semantic_by_id)
    ):
        raise ValueError("Question IDs do not align across evaluation artifacts")
    for question_id, (_, token_correct) in token_by_id.items():
        if token_correct != correctness_by_id[question_id]:
            raise ValueError(
                f"Token entropy correctness disagrees for {question_id}"
            )
    y = np.asarray([correctness_by_id[question_id] for question_id in question_ids])
    if not np.array_equal(saved_correct, y):
        raise ValueError("Saved hidden-state labels disagree with correctness source")
    if (
        np.unique(y).size != 2
        or np.bincount(y, minlength=2).min() < minimum_class_count
    ):
        raise ValueError(
            "Nested cross-validation requires at least "
            f"{minimum_class_count} questions per label"
        )

    semantic = np.asarray([semantic_by_id[question_id] for question_id in question_ids])
    token = np.asarray(
        [token_by_id[question_id][0] for question_id in question_ids]
    )
    finite_array(semantic, "Semantic entropy")
    finite_array(token, "Token entropy")
    return question_ids.tolist(), features, y.astype(int), semantic, token


def nested_oof(
    features: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    outer_folds: int = OUTER_FOLDS,
    inner_folds: int = INNER_FOLDS,
    outer_repeats: int = OUTER_REPEATS,
    regularization_grid: tuple[float, ...] = REGULARIZATION_GRID,
    threshold: float = CLASSIFICATION_THRESHOLD,
):
    """Run nested CV using the supplied experiment settings."""
    return _nested_oof(
        features,
        y,
        seed=seed,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        outer_repeats=outer_repeats,
        regularization_grid=regularization_grid,
        threshold=threshold,
    )


def bootstrap_intervals(
    y: np.ndarray,
    uncertainty: np.ndarray,
    prediction: np.ndarray,
    question_ids: list[str],
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    values = {key: [] for key in ("auroc_incorrect", "aurac", "spearman_uncertainty_vs_correct")}
    for batch_start in range(0, bootstrap_resamples, 32):
        samples = rng.integers(
            0,
            len(y),
            size=(min(32, bootstrap_resamples - batch_start), len(y)),
        )
        for indices in samples:
            sample_y = y[indices]
            if np.unique(sample_y).size < 2:
                continue
            sample_ids = [question_ids[index] for index in indices]
            sample_uncertainty = uncertainty[indices]
            sample_prediction = prediction[indices]
            metrics = metric_values(
                sample_y, sample_uncertainty, sample_prediction, sample_ids
            )
            for key in values:
                values[key].append(metrics[key])
    return {
        f"{key}_ci95": [
            float(np.percentile(np.asarray(metric_values_list), 2.5)),
            float(np.percentile(np.asarray(metric_values_list), 97.5)),
        ]
        for key, metric_values_list in values.items()
    }


def configuration_features(
    hidden: np.ndarray,
    semantic: np.ndarray,
    token: np.ndarray,
) -> Iterator[tuple[str, str, np.ndarray]]:
    for hidden_index in range(hidden.shape[1]):
        for pooling_index, pooling in enumerate(EXPECTED_POOLING):
            yield (
                f"hidden_state_{hidden_index}_{pooling}",
                "hidden_state",
                hidden[:, hidden_index, pooling_index, :],
            )
    yield "semantic_entropy", "semantic_entropy", semantic[:, None]
    yield "token_entropy", "token_entropy", token[:, None]
    yield (
        "semantic_plus_token_entropy",
        "entropy_combined",
        np.column_stack((semantic, token)),
    )
    for hidden_index in range(hidden.shape[1]):
        for pooling_index, pooling in enumerate(EXPECTED_POOLING):
            yield (
                f"hidden_state_{hidden_index}_{pooling}_plus_entropy",
                "hidden_plus_entropy",
                np.column_stack(
                    (
                        hidden[:, hidden_index, pooling_index, :],
                        semantic,
                        token,
                    )
                ),
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-features", type=Path, required=True)
    parser.add_argument("--hidden-metadata", type=Path, required=True)
    parser.add_argument("--correctness-file", type=Path, required=True)
    parser.add_argument("--token-entropy-file", type=Path, required=True)
    parser.add_argument("--semantic-entropy-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-prefix", default="hidden_state_predictive_evaluation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--outer-folds", type=int)
    parser.add_argument("--inner-folds", type=int)
    parser.add_argument("--outer-repeats", type=int)
    parser.add_argument("--regularization-grid", type=float, nargs="+")
    parser.add_argument("--classification-threshold", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bootstrap-resamples", type=int)
    args = parser.parse_args(argv)
    try:
        config = load_yaml_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    evaluation_config = config.get("evaluation", {})
    if not isinstance(evaluation_config, dict):
        parser.error("Configuration section 'evaluation' must be an object")
    outer_folds = (
        args.outer_folds
        if args.outer_folds is not None
        else evaluation_config.get("outer_folds")
    )
    inner_folds = (
        args.inner_folds
        if args.inner_folds is not None
        else evaluation_config.get("inner_folds")
    )
    outer_repeats = (
        args.outer_repeats
        if args.outer_repeats is not None
        else evaluation_config.get("outer_repeats")
    )
    configured_grid = (
        args.regularization_grid
        if args.regularization_grid is not None
        else evaluation_config.get("regularization_grid")
    )
    classification_threshold = (
        args.classification_threshold
        if args.classification_threshold is not None
        else evaluation_config.get(
            "classification_threshold"
        )
    )
    random_seed = (
        args.seed
        if args.seed is not None
        else evaluation_config.get("random_seed")
    )
    bootstrap_resamples = (
        args.bootstrap_resamples
        if args.bootstrap_resamples is not None
        else evaluation_config.get("bootstrap_resamples")
    )
    if any(
        type(value) is not int
        for value in (
            outer_folds,
            inner_folds,
            outer_repeats,
            bootstrap_resamples,
            random_seed,
        )
    ):
        parser.error("Configured fold counts, bootstrap count, and seed must be integers")
    if not isinstance(configured_grid, (tuple, list)) or not configured_grid:
        parser.error("Configured regularization grid must be a non-empty sequence")
    regularization_grid = tuple(configured_grid)
    if any(not isinstance(value, (int, float)) for value in regularization_grid):
        parser.error("Configured regularization values must be numeric")
    if not isinstance(classification_threshold, (int, float)):
        parser.error("Configured classification threshold must be numeric")
    if bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be positive")
    if any(fold_count < 2 for fold_count in (outer_folds, inner_folds)):
        raise ValueError("CV folds must be at least 2")
    if outer_repeats < 1:
        raise ValueError("CV repeats must be positive")
    if not regularization_grid or any(value <= 0 for value in regularization_grid):
        raise ValueError("Regularization values must be positive")
    if not 0 <= classification_threshold <= 1:
        raise ValueError("Classification threshold must be between 0 and 1")
    output_dir = args.output_dir or args.hidden_features.parent / "evaluation"

    question_ids, hidden, y, semantic, token = load_inputs(
        args.hidden_features,
        args.hidden_metadata,
        args.correctness_file,
        args.token_entropy_file,
        args.semantic_entropy_file,
        minimum_class_count=outer_folds * inner_folds,
    )
    configuration_count = (
        hidden.shape[1] * len(EXPECTED_POOLING) * 2 + 3
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_metrics = output_dir / f"{args.output_prefix}.csv"
    output_predictions = output_dir / f"{args.output_prefix}_oof_predictions.csv"
    output_json = output_dir / f"{args.output_prefix}.json"
    output_report = output_dir / f"{args.output_prefix}_report.md"
    metric_rows: list[dict[str, Any]] = []
    prediction_fields = (
        "configuration",
        "question_id",
        "correct",
        "predicted_correct_probability",
        "uncertainty_score",
        "predicted_correct_at_0_5",
    )
    with output_predictions.open(
        "w", encoding="utf-8", newline=""
    ) as predictions_file:
        prediction_writer = csv.DictWriter(
            predictions_file, fieldnames=prediction_fields
        )
        prediction_writer.writeheader()
        for configuration_index, (name, family, features) in enumerate(
            configuration_features(hidden, semantic, token)
        ):
            scores, predictions, best_cs = nested_oof(
                features,
                y,
                seed=random_seed,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                outer_repeats=outer_repeats,
                regularization_grid=regularization_grid,
                threshold=classification_threshold,
            )
            uncertainty = 1.0 - scores
            metrics = metric_values(y, uncertainty, predictions, question_ids)
            intervals = bootstrap_intervals(
                y,
                uncertainty,
                predictions,
                question_ids,
                bootstrap_resamples,
                seed=random_seed,
            )
            hidden_index = ""
            pooling = ""
            if name.startswith("hidden_state_"):
                parts = name.split("_")
                hidden_index = parts[2]
                pooling = parts[3]
            row = {
                "configuration": name,
                "family": family,
                "hidden_state_index": hidden_index,
                "pooling_strategy": pooling,
                "feature_dimension": int(features.shape[1]),
                "outer_folds": outer_folds,
                "inner_folds": inner_folds,
                "outer_repeats": outer_repeats,
                "best_C_by_outer_fold": json.dumps(best_cs),
                **metrics,
                **intervals,
            }
            metric_rows.append(row)
            prediction_writer.writerows(
                {
                    "configuration": name,
                    "question_id": question_id,
                    "correct": int(label),
                    "predicted_correct_probability": float(score),
                    "uncertainty_score": float(1.0 - score),
                    "predicted_correct_at_0_5": int(prediction),
                }
                for question_id, label, score, prediction in zip(
                    question_ids, y, scores, predictions
                )
            )
            print(
                f"Evaluated {configuration_index + 1}/{configuration_count}: {name}"
            )

    with output_metrics.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    results = {
        "experiment": "hidden_state_predictive_evaluation",
        "question_unit": "one independent question-level sample",
        "inputs": {
            "hidden_features": str(args.hidden_features),
            "correctness": str(args.correctness_file),
            "semantic_entropy": str(args.semantic_entropy_file),
            "token_entropy": str(args.token_entropy_file),
        },
        "data_audit": {
            "questions": len(question_ids),
            "correct": int(y.sum()),
            "incorrect": int((1 - y).sum()),
            "hidden_shape": list(hidden.shape),
            "hidden_dtype": str(hidden.dtype),
            "all_features_finite": True,
        },
        "settings": {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "outer_repeats": outer_repeats,
            "regularization_grid": list(regularization_grid),
            "scaler": "StandardScaler inside Pipeline and fitted on training folds",
            "classifier": "LogisticRegression solver=lbfgs",
            "selection_metric": "training-fold inner-CV AUROC",
            "primary_metric": "AUROC for incorrectness using 1 - P(correct)",
            "spearman_definition": "Spearman(uncertainty score, correctness), expected negative",
            "aurac": "highest uncertainty rejected first; question_id ascending tie-break",
            "classification_threshold": classification_threshold,
            "bootstrap_resamples": bootstrap_resamples,
            "random_seed": random_seed,
            "prediction_output": str(output_predictions),
        },
        "configurations": metric_rows,
    }
    output_json.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(results, output_report)


def write_report(results: dict[str, Any], output_path: Path) -> None:
    settings = results["settings"]
    bootstrap_resamples = settings["bootstrap_resamples"]
    rows = results["configurations"]
    baselines = {
        row["configuration"]: row
        for row in rows
        if row["configuration"]
        in {"semantic_entropy", "token_entropy", "semantic_plus_token_entropy"}
    }
    hidden_only = [
        row for row in rows if row["family"] == "hidden_state"
    ]
    hidden_combined = [
        row for row in rows if row["family"] == "hidden_plus_entropy"
    ]
    best_hidden_only = max(hidden_only, key=lambda row: row["auroc_incorrect"])
    best_hidden_combined = max(
        hidden_combined, key=lambda row: row["auroc_incorrect"]
    )
    lines = [
        "# Hidden-State Predictive Evaluation",
        "",
        "## Research question",
        "",
        "This experiment tests whether question-level hidden-state representations "
        "predict the correctness of a separate low-temperature answer. It does not "
        "establish causality or generalization beyond this dataset.",
        "",
        "## Data audit",
        "",
        f"- Questions: {results['data_audit']['questions']}.",
        f"- Correct/incorrect labels: {results['data_audit']['correct']}/"
        f"{results['data_audit']['incorrect']}.",
        f"- Hidden feature shape and dtype: `{results['data_audit']['hidden_shape']}`, "
        f"`{results['data_audit']['hidden_dtype']}`.",
        "- Question IDs and labels were joined by exact `question_id` across all "
        "input artifacts; no original artifact was rewritten.",
        "",
        "## Methodology",
        "",
        "- Each question is one independent sample; answer repetitions are not "
        "treated as independent labeled examples.",
        f"- Every configuration uses {settings['outer_folds']}-fold outer stratified "
        "cross-validation. "
        f"Regularization is selected by {settings['inner_folds']}-fold inner stratified CV "
        "on the outer-training fold only.",
        "- Standardization is inside the scikit-learn pipeline and is fitted only "
        "on each training fold.",
        "- AUROC is for incorrectness, using uncertainty `1 - P(correct)`.",
        "- Spearman is `Spearman(uncertainty, correctness)`; more uncertainty "
        "should correspond to lower correctness, so negative values are expected.",
        "- AURAC rejects highest uncertainty first and breaks exact ties by "
        "ascending question ID.",
        f"- Classification metrics use threshold `P(correct) >= "
        f"{settings['classification_threshold']}`.",
        f"- Confidence intervals use {bootstrap_resamples:,} question-level "
        f"resamples with seed {settings['random_seed']}.",
        "",
        "## Results",
        "",
        f"All {len(rows)} configurations are saved in the accompanying CSV and JSON. "
        "The table below gives the baseline point estimates:",
        "",
        "| Configuration | AUROC incorrect | AURAC | Spearman | Accuracy | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in (
        "semantic_entropy",
        "token_entropy",
        "semantic_plus_token_entropy",
    ):
        row = baselines[name]
        lines.append(
            f"| {name} | {row['auroc_incorrect']:.4f} | {row['aurac']:.4f} | "
            f"{row['spearman_uncertainty_vs_correct']:.4f} | "
            f"{row['accuracy_at_0_5']:.4f} | {row['f1_at_0_5']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The best hidden-only and hidden-plus-entropy configurations by "
            "OOF incorrectness AUROC were:",
            "",
            "| Family | Configuration | AUROC incorrect | AURAC | Spearman |",
            "|---|---|---:|---:|---:|",
            (
                f"| hidden-only | {best_hidden_only['configuration']} | "
                f"{best_hidden_only['auroc_incorrect']:.4f} | "
                f"{best_hidden_only['aurac']:.4f} | "
                f"{best_hidden_only['spearman_uncertainty_vs_correct']:.4f} |"
            ),
            (
                f"| hidden + entropy | {best_hidden_combined['configuration']} | "
                f"{best_hidden_combined['auroc_incorrect']:.4f} | "
                f"{best_hidden_combined['aurac']:.4f} | "
                f"{best_hidden_combined['spearman_uncertainty_vs_correct']:.4f} |"
            ),
        ]
    )
    lines.extend(
        [
            "",
            "Hidden-state configurations are reported exhaustively rather than "
            "selecting only the best result. Because "
            f"{len(hidden_only)} hidden-state "
            "configurations are screened, the highest observed score is "
            "descriptive and is not by itself evidence of statistical superiority. "
            "No multiplicity-adjusted claim is made.",
            "",
            "## Limitations",
            "",
            f"- The sample contains {results['data_audit']['questions']} questions "
            f"and {results['data_audit']['correct']} correct labels.",
            "- OOF predictions support leakage-controlled evaluation, but the "
            "small sample makes confidence intervals wide.",
            "- Bootstrap intervals quantify question-level resampling variability; "
            "they do not correct for all model-selection uncertainty across the "
            f"{len(hidden_only)} hidden-state configurations.",
            "- Hidden states are representations, not direct uncertainty measures.",
            "- No claim is made about causal effects or performance on new datasets.",
            "",
            "Complete per-configuration metrics, OOF predictions, settings, and "
            "bootstrap intervals are saved in the accompanying output files.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
