"""Compare predictor-state and post-token dispersion as uncertainty features."""
import csv
import json
import argparse
from pathlib import Path
from typing import Any

import numpy as np

from scripts.evaluation import evaluate_hidden_state_predictive as base


def dispersion_from_npz(
    path: Path,
    question_ids: list[str],
    feature_selector: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    answer_ids = None
    answer_counts = None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            features = data["features"]
            answer_ids = data["question_id"].astype(str)
            answer_indices = data["answer_index"]
    elif path.suffix == ".npy":
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        answer_indices = np.load(
            path.parent / "answer_indices.npy", mmap_mode="r", allow_pickle=False
        )
        answer_counts = np.load(
            path.parent / "answer_counts.npy", mmap_mode="r", allow_pickle=False
        )
        saved_ids = np.load(path.parent / "question_ids.npy", allow_pickle=False)
        if not np.array_equal(
            saved_ids, np.asarray(question_ids, dtype=saved_ids.dtype)
        ):
            raise ValueError(f"Question ID mapping does not match in {path}")
    else:
        raise ValueError("Answer features must be stored as .npz or .npy")
    if features.ndim < 2:
        raise ValueError(f"Invalid feature shape in {path}: {features.shape}")
    if answer_indices.shape != (features.shape[0],):
        raise ValueError(f"Invalid mapping shapes in {path}")
    if not np.issubdtype(answer_indices.dtype, np.integer):
        raise ValueError(f"Answer indices are not integers in {path}")
    base.finite_array(features, f"Features from {path}")
    if answer_counts is not None:
        if (
            answer_counts.shape != (len(question_ids),)
            or int(answer_counts.sum()) != features.shape[0]
            or np.any(answer_counts <= 0)
        ):
            raise ValueError(f"Invalid answer counts in {path}")
        result = np.empty(len(question_ids), dtype=np.float64)
        offset = 0
        for question_index, question_id in enumerate(question_ids):
            count = int(answer_counts[question_index])
            stop = offset + count
            for start in range(0, count, 64):
                end = min(start + 64, count)
                if not np.array_equal(
                    answer_indices[offset + start : offset + end],
                    np.arange(start, end, dtype=answer_indices.dtype),
                ):
                    raise ValueError(
                        f"Invalid answer indices for {question_id} in {path}"
                    )
            centroid = None
            for start in range(offset, stop, 64):
                selected = feature_selector(
                    features[start : min(start + 64, stop)]
                ).astype(np.float64)
                if selected.ndim != 2 or selected.shape[1] == 0:
                    raise ValueError(f"Unexpected selected shape in {path}: {selected.shape}")
                if centroid is None:
                    centroid = np.zeros(selected.shape[1], dtype=np.float64)
                centroid += selected.sum(axis=0, dtype=np.float64)
            if centroid is None:
                raise ValueError(f"No answer features for {question_id} in {path}")
            centroid /= count
            distance_sum = 0.0
            for start in range(offset, stop, 64):
                selected = feature_selector(
                    features[start : min(start + 64, stop)]
                ).astype(np.float64)
                distance_sum += float(
                    np.linalg.norm(selected - centroid, axis=1).sum(dtype=np.float64)
                )
            result[question_index] = distance_sum / count
            offset = stop
    else:
        if answer_ids is None:
            raise ValueError(f"Missing answer IDs in {path}")
        if answer_ids.shape != (features.shape[0],):
            raise ValueError(f"Invalid answer ID shape in {path}")
        rows_by_question: dict[str, list[tuple[int, int]]] = {
            question_id: [] for question_id in question_ids
        }
        for row, (question_id, answer_index) in enumerate(
            zip(answer_ids, answer_indices)
        ):
            if question_id not in rows_by_question:
                raise ValueError(f"Unknown question ID in {path}: {question_id}")
            rows_by_question[question_id].append((int(answer_index), row))
        result = np.empty(len(question_ids), dtype=np.float64)
        for question_index, question_id in enumerate(question_ids):
            pairs = sorted(rows_by_question[question_id])
            if not pairs or [index for index, _ in pairs] != list(range(len(pairs))):
                raise ValueError(
                    f"Invalid answer indices for {question_id} in {path}"
                )
            rows = [row for _, row in pairs]
            centroid = None
            for start in range(0, len(rows), 64):
                selected = feature_selector(
                    features[rows[start : start + 64]]
                ).astype(np.float64)
                if selected.ndim != 2 or selected.shape[1] == 0:
                    raise ValueError(f"Unexpected selected shape in {path}: {selected.shape}")
                if centroid is None:
                    centroid = np.zeros(selected.shape[1], dtype=np.float64)
                centroid += selected.sum(axis=0, dtype=np.float64)
            if centroid is None:
                raise ValueError(f"No answer features for {question_id} in {path}")
            centroid /= len(rows)
            distance_sum = 0.0
            for start in range(0, len(rows), 64):
                selected = feature_selector(
                    features[rows[start : start + 64]]
                ).astype(np.float64)
                distance_sum += float(
                    np.linalg.norm(selected - centroid, axis=1).sum(dtype=np.float64)
                )
            result[question_index] = distance_sum / len(rows)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f"Invalid dispersion values in {path}")
    return result, {
        "path": str(path),
        "input_shape": list(features.shape),
        "input_dtype": str(features.dtype),
        "dispersion_dtype": str(result.dtype),
        "all_finite": bool(np.isfinite(result).all()),
    }


def paired_bootstrap(
    y: np.ndarray,
    scores: dict[str, dict[str, np.ndarray]],
    question_ids: list[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    comparisons = {"B_minus_A": ("B", "A"), "C_minus_A": ("C", "A"), "C_minus_B": ("C", "B")}
    metric_names = (
        "auroc_incorrect",
        "aurac",
        "spearman_uncertainty_vs_correct",
        "accuracy_at_0_5",
        "precision_at_0_5",
        "recall_at_0_5",
        "f1_at_0_5",
    )
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for comparison, (left, right) in comparisons.items():
        distributions = {metric: [] for metric in metric_names}
        undefined = {metric: 0 for metric in metric_names}
        for batch_start in range(0, resamples, 32):
            samples = rng.integers(
                0, len(y), size=(min(32, resamples - batch_start), len(y))
            )
            for indices in samples:
                sample_y = y[indices]
                if np.unique(sample_y).size < 2:
                    undefined["auroc_incorrect"] += 1
                    undefined["spearman_uncertainty_vs_correct"] += 1
                    continue
                sample_ids = [question_ids[index] for index in indices]
                left_metrics = base.metric_values(
                    sample_y,
                    scores[left]["uncertainty"][indices],
                    scores[left]["prediction"][indices],
                    sample_ids,
                )
                right_metrics = base.metric_values(
                    sample_y,
                    scores[right]["uncertainty"][indices],
                    scores[right]["prediction"][indices],
                    sample_ids,
                )
                for metric in metric_names:
                    distributions[metric].append(
                        float(left_metrics[metric] - right_metrics[metric])
                    )
        intervals = {}
        valid = {}
        for metric, values in distributions.items():
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            valid[metric] = int(finite.size)
            intervals[metric] = [
                float(np.percentile(finite, 2.5)),
                float(np.percentile(finite, 97.5)),
            ]
        output[comparison] = {
            "difference": f"{left} minus {right}",
            "confidence_intervals_95": intervals,
            "valid_samples": valid,
            "undefined_samples": undefined,
        }
    return {
        "resamples": resamples,
        "random_seed": seed,
        "comparisons": output,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-features", type=Path, required=True)
    parser.add_argument("--hidden-metadata", type=Path, required=True)
    parser.add_argument("--correctness-file", type=Path, required=True)
    parser.add_argument("--token-entropy-file", type=Path, required=True)
    parser.add_argument("--semantic-entropy-file", type=Path, required=True)
    parser.add_argument("--predictor-answer-features", type=Path, required=True)
    parser.add_argument("--post-token-answer-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--output-prefix", default="predictor_vs_post_token_dispersion"
    )
    parser.add_argument("--bootstrap-resamples", type=int)
    parser.add_argument("--config", type=Path, default=base.DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    try:
        settings = base.load_evaluation_settings(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")
    seed = settings.get("random_seed")
    bootstrap_resamples = (
        args.bootstrap_resamples
        if args.bootstrap_resamples is not None
        else settings.get("metric_bootstrap_resamples")
    )
    outer_folds = settings.get("outer_folds")
    inner_folds = settings.get("inner_folds")
    outer_repeats = settings.get("outer_repeats")
    regularization_grid = settings.get("regularization_grid")
    threshold = settings.get("classification_threshold")
    if (
        type(seed) is not int
        or type(bootstrap_resamples) is not int
        or type(outer_folds) is not int
        or type(inner_folds) is not int
        or type(outer_repeats) is not int
        or not isinstance(regularization_grid, list)
        or not isinstance(threshold, (int, float))
    ):
        parser.error("Configured evaluation settings are invalid")
    output_dir = (
        args.output_dir
        or args.predictor_answer_features.parent / "comparison_evaluation"
    )
    if bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be positive")

    question_ids, _, y, semantic, token = base.load_inputs(
        args.hidden_features,
        args.hidden_metadata,
        args.correctness_file,
        args.token_entropy_file,
        args.semantic_entropy_file,
        minimum_class_count=outer_folds * inner_folds,
    )
    metadata = base.load_json(args.hidden_metadata)
    pooling = metadata.get("pooling_strategies")
    if not isinstance(pooling, list) or "mean" not in pooling:
        raise ValueError("Original metadata does not define mean pooling")
    mean_pooling_index = pooling.index("mean")
    hidden_index = metadata.get("num_hidden_state_indices", 0) - 1
    if type(hidden_index) is not int or hidden_index < 0:
        raise ValueError("Hidden-state metadata does not define a valid final index")
    predictor_dispersion, predictor_audit = dispersion_from_npz(
        args.predictor_answer_features,
        question_ids,
        lambda values: values[:, hidden_index, mean_pooling_index, :],
    )
    post_token_dispersion, post_token_audit = dispersion_from_npz(
        args.post_token_answer_features,
        question_ids,
        lambda values: values,
    )
    features = {
        "A": np.column_stack((semantic, token)),
        "B": np.column_stack((semantic, token, predictor_dispersion)),
        "C": np.column_stack((semantic, token, post_token_dispersion)),
    }
    names = {
        "A": "semantic_plus_token_entropy",
        "B": "semantic_plus_token_entropy_plus_predictor_dispersion",
        "C": "semantic_plus_token_entropy_plus_post_token_dispersion",
    }
    results: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, np.ndarray]] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    output_metrics = output_dir / f"{args.output_prefix}_metrics.csv"
    output_predictions = output_dir / f"{args.output_prefix}_oof.csv"
    output_json = output_dir / f"{args.output_prefix}_results.json"
    output_report = output_dir / f"{args.output_prefix}_report.md"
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
        for key in ("A", "B", "C"):
            probability, prediction, best_c = base.nested_oof(
                features[key],
                y,
                seed=seed,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                outer_repeats=outer_repeats,
                regularization_grid=tuple(regularization_grid),
                threshold=float(threshold),
            )
            uncertainty = 1.0 - probability
            scores[key] = {"uncertainty": uncertainty, "prediction": prediction}
            results[key] = {
                "configuration": names[key],
                "feature_dimension": int(features[key].shape[1]),
                "best_C_by_outer_fold": best_c,
                **base.metric_values(y, uncertainty, prediction, question_ids),
            }
            prediction_writer.writerows(
                {
                    "configuration": names[key],
                    "question_id": question_id,
                    "correct": int(label),
                    "predicted_correct_probability": float(probability_value),
                    "uncertainty_score": float(uncertainty_value),
                    "predicted_correct_at_0_5": int(prediction_value),
                }
                for question_id, label, probability_value, uncertainty_value, prediction_value in zip(
                    question_ids, y, probability, uncertainty, prediction
                )
            )
    bootstrap = paired_bootstrap(
        y, scores, question_ids, bootstrap_resamples, seed
    )

    rows = [results[key] for key in ("A", "B", "C")]
    with output_metrics.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    output = {
        "experiment": "predictor_vs_post_token_dispersion",
        "configurations": results,
        "paired_bootstrap": bootstrap,
        "data_audit": {
            "questions": len(question_ids),
            "correct": int(y.sum()),
            "incorrect": int((1 - y).sum()),
            "question_ids_match": True,
            "mean_pooling_index": mean_pooling_index,
            "hidden_state_index": hidden_index,
            "predictor_dispersion": predictor_audit,
            "post_token_dispersion": post_token_audit,
            "all_features_finite": True,
        },
        "settings": {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "outer_repeats": outer_repeats,
            "shuffle": True,
            "random_state": seed,
            "regularization_grid": list(regularization_grid),
            "classifier": "LogisticRegression solver=lbfgs max_iter=1000",
            "scaler": "StandardScaler inside Pipeline",
            "selection_metric": "inner-fold AUROC",
            "uncertainty": "1 - P(correct)",
            "dispersion_arithmetic": "float64",
            "bootstrap_resamples": bootstrap_resamples,
        },
    }
    output_json.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Predictor-State vs Post-Token Dispersion",
        "",
        "| Configuration | AUROC | AURAC | Spearman | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("A", "B", "C"):
        row = results[key]
        lines.append(
            f"| {row['configuration']} | {row['auroc_incorrect']:.6f} | "
            f"{row['aurac']:.6f} | {row['spearman_uncertainty_vs_correct']:.6f} | "
            f"{row['accuracy_at_0_5']:.6f} | {row['precision_at_0_5']:.6f} | "
            f"{row['recall_at_0_5']:.6f} | {row['f1_at_0_5']:.6f} |"
        )
    lines.extend(["", "## Paired bootstrap intervals", "", "```json", json.dumps(bootstrap, indent=2), "```"])
    output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved metrics to {output_metrics}")
    print(f"Saved predictions to {output_predictions}")
    print(f"Saved results to {output_json}")
    print(f"Saved report to {output_report}")


if __name__ == "__main__":
    main()
