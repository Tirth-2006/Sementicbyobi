"""Evaluate post-token dispersion as an incremental correctness predictor."""
import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.evaluation import evaluate_hidden_state_predictive as base


def load_post_token_dispersion(
    question_ids: list[str],
    path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    answer_ids: np.ndarray | None = None
    answer_counts: np.ndarray | None = None
    saved_question_ids: np.ndarray | None = None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            features = data["features"]
            answer_ids = data["question_id"].astype(str)
            answer_indices = data["answer_index"]
    elif path.suffix == ".npy":
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        answer_indices = np.load(
            path.parent / "answer_indices.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        answer_counts = np.load(
            path.parent / "answer_counts.npy", mmap_mode="r", allow_pickle=False
        )
        saved_question_ids = np.load(
            path.parent / "question_ids.npy", allow_pickle=False
        ).astype(str)
    else:
        raise ValueError("Post-token features must be stored as .npz or .npy")

    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError(f"Unexpected post-token feature shape: {features.shape}")
    if features.dtype != np.float32:
        raise ValueError(f"Unexpected post-token feature dtype: {features.dtype}")
    if not np.issubdtype(answer_indices.dtype, np.integer):
        raise ValueError("Post-token answer indices must be integers")
    base.finite_array(features, "Post-token features")
    if path.suffix == ".npy":
        if answer_counts is None or saved_question_ids is None:
            raise ValueError("Missing post-token question/answer sidecars")
        if (
            saved_question_ids.shape != (len(question_ids),)
            or not np.array_equal(
                saved_question_ids,
                np.asarray(question_ids, dtype=saved_question_ids.dtype),
            )
            or answer_counts.shape != (len(question_ids),)
            or answer_indices.shape != (features.shape[0],)
            or int(answer_counts.sum()) != features.shape[0]
            or np.any(answer_counts <= 0)
        ):
            raise ValueError("Invalid post-token question/answer mappings")
        dispersions = np.empty(len(question_ids), dtype=np.float64)
        offset = 0
        for question_index, question_id in enumerate(question_ids):
            count = int(answer_counts[question_index])
            stop = offset + count
            for relative_start in range(0, count, 64):
                relative_stop = min(relative_start + 64, count)
                if not np.array_equal(
                    answer_indices[offset + relative_start : offset + relative_stop],
                    np.arange(relative_start, relative_stop, dtype=answer_indices.dtype),
                ):
                    raise ValueError(f"Invalid answer mapping for {question_id}")
            centroid = np.zeros(features.shape[1], dtype=np.float64)
            for start in range(offset, stop, 64):
                chunk = np.asarray(
                    features[start : min(start + 64, stop)], dtype=np.float64
                )
                centroid += chunk.sum(axis=0, dtype=np.float64)
            centroid /= count
            distance_sum = 0.0
            for start in range(offset, stop, 64):
                chunk = np.asarray(
                    features[start : min(start + 64, stop)], dtype=np.float64
                )
                distance_sum += float(
                    np.linalg.norm(chunk - centroid, axis=1).sum(dtype=np.float64)
                )
            question_dispersion = distance_sum / count
            if not np.isfinite(question_dispersion) or question_dispersion < 0:
                raise ValueError(f"Invalid dispersion for {question_id}")
            dispersions[question_index] = question_dispersion
            offset = stop
        return dispersions, {
            "answer_shape": list(features.shape),
            "answer_dtype": str(features.dtype),
            "dispersion_dtype": str(dispersions.dtype),
            "all_finite": bool(np.isfinite(dispersions).all()),
        }

    if answer_ids is None:
        raise ValueError("Missing post-token answer IDs")
    if (
        answer_ids.shape != (features.shape[0],)
        or answer_indices.shape != (features.shape[0],)
    ):
        raise ValueError("Invalid post-token mapping shapes")
    rows_by_question: dict[str, list[tuple[int, int]]] = {
        question_id: [] for question_id in question_ids
    }
    for row, (question_id, answer_index) in enumerate(
        zip(answer_ids, answer_indices)
    ):
        if question_id not in rows_by_question:
            raise ValueError(f"Unknown post-token question ID: {question_id}")
        rows_by_question[question_id].append((int(answer_index), row))

    dispersion_by_id: dict[str, float] = {}
    for question_id, pairs in rows_by_question.items():
        pairs.sort()
        if not pairs or [answer_index for answer_index, _ in pairs] != list(
            range(len(pairs))
        ):
            raise ValueError(f"Invalid answer mapping for {question_id}")
        answer_vectors = features[[row for _, row in pairs]].astype(np.float64)
        centroid = answer_vectors.mean(axis=0, dtype=np.float64)
        distances = np.linalg.norm(answer_vectors - centroid, axis=1)
        dispersion = float(distances.mean(dtype=np.float64))
        if not np.isfinite(dispersion) or dispersion < 0:
            raise ValueError(f"Invalid dispersion for {question_id}")
        dispersion_by_id[question_id] = dispersion

    if set(dispersion_by_id) != set(question_ids):
        raise ValueError("Post-token question IDs do not match evaluator IDs")
    dispersion = np.asarray(
        [dispersion_by_id[question_id] for question_id in question_ids],
        dtype=np.float64,
    )
    return dispersion, {
        "answer_shape": list(features.shape),
        "answer_dtype": str(features.dtype),
        "dispersion_dtype": str(dispersion.dtype),
        "all_finite": bool(np.isfinite(dispersion).all()),
    }


def metric_difference_bootstrap(
    y: np.ndarray,
    combined_uncertainty: np.ndarray,
    combined_predictions: np.ndarray,
    extended_uncertainty: np.ndarray,
    extended_predictions: np.ndarray,
    question_ids: list[str],
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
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
    distributions = {name: [] for name in metric_names}
    undefined = {name: 0 for name in metric_names}
    for batch_start in range(0, bootstrap_resamples, 32):
        samples = rng.integers(
            0,
            len(y),
            size=(min(32, bootstrap_resamples - batch_start), len(y)),
        )
        for indices in samples:
            sample_y = y[indices]
            if np.unique(sample_y).size < 2:
                undefined["auroc_incorrect"] += 1
                undefined["spearman_uncertainty_vs_correct"] += 1
                continue
            sample_ids = [question_ids[index] for index in indices]
            combined = base.metric_values(
                sample_y,
                combined_uncertainty[indices],
                combined_predictions[indices],
                sample_ids,
            )
            extended = base.metric_values(
                sample_y,
                extended_uncertainty[indices],
                extended_predictions[indices],
                sample_ids,
            )
            for name in metric_names:
                difference = extended[name] - combined[name]
                distributions[name].append(float(difference))

    intervals: dict[str, list[float]] = {}
    valid_samples: dict[str, int] = {}
    for name, values in distributions.items():
        finite_values = np.asarray(values, dtype=float)
        finite_values = finite_values[np.isfinite(finite_values)]
        valid_samples[name] = int(finite_values.size)
        if finite_values.size == 0:
            intervals[name] = [float("nan"), float("nan")]
        else:
            intervals[name] = [
                float(np.percentile(finite_values, 2.5)),
                float(np.percentile(finite_values, 97.5)),
            ]
    return {
        "comparison": "semantic_plus_token_entropy_plus_post_token_dispersion "
        "minus semantic_plus_token_entropy",
        "resamples": bootstrap_resamples,
        "random_seed": seed,
        "confidence_intervals_95": intervals,
        "valid_samples": valid_samples,
        "undefined_samples": undefined,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-features", type=Path, required=True)
    parser.add_argument("--hidden-metadata", type=Path, required=True)
    parser.add_argument("--correctness-file", type=Path, required=True)
    parser.add_argument("--token-entropy-file", type=Path, required=True)
    parser.add_argument("--semantic-entropy-file", type=Path, required=True)
    parser.add_argument("--post-token-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--output-prefix", default="post_token_dispersion_predictive_evaluation"
    )
    parser.add_argument("--bootstrap-resamples", type=int)
    parser.add_argument("--config", type=Path, default=base.DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    output_dir = args.output_dir or args.post_token_features.parent / "evaluation"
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
    dispersion, dispersion_audit = load_post_token_dispersion(
        question_ids, args.post_token_features
    )
    configurations = {
        "semantic_entropy": semantic[:, None],
        "token_entropy": token[:, None],
        "semantic_plus_token_entropy": np.column_stack((semantic, token)),
        "semantic_plus_token_entropy_plus_post_token_dispersion": np.column_stack(
            (semantic, token, dispersion)
        ),
    }
    results: dict[str, dict[str, Any]] = {}
    combined_uncertainty: np.ndarray | None = None
    combined_predictions: np.ndarray | None = None
    extended_uncertainty: np.ndarray | None = None
    extended_predictions: np.ndarray | None = None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_metrics = output_dir / f"{args.output_prefix}.csv"
    output_predictions = output_dir / f"{args.output_prefix}_oof_predictions.csv"
    output_json = output_dir / f"{args.output_prefix}.json"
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
        for name, features in configurations.items():
            scores, predictions, best_cs = base.nested_oof(
                features,
                y,
                seed=seed,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                outer_repeats=outer_repeats,
                regularization_grid=tuple(regularization_grid),
                threshold=float(threshold),
            )
            uncertainty = 1.0 - scores
            metrics = base.metric_values(y, uncertainty, predictions, question_ids)
            results[name] = {
                "configuration": name,
                "feature_dimension": int(features.shape[1]),
                "best_C_by_outer_fold": best_cs,
                **metrics,
            }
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
            if name == "semantic_plus_token_entropy":
                combined_uncertainty = uncertainty
                combined_predictions = predictions
            elif name == "semantic_plus_token_entropy_plus_post_token_dispersion":
                extended_uncertainty = uncertainty
                extended_predictions = predictions

    if (
        combined_uncertainty is None
        or combined_predictions is None
        or extended_uncertainty is None
        or extended_predictions is None
    ):
        raise ValueError("Missing paired configurations for bootstrap comparison")
    paired_bootstrap = metric_difference_bootstrap(
        y,
        combined_uncertainty,
        combined_predictions,
        extended_uncertainty,
        extended_predictions,
        question_ids,
        bootstrap_resamples,
        seed,
    )

    with output_metrics.open("w", encoding="utf-8", newline="") as file:
        rows = list(results.values())
        fieldnames = list(rows[0])
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    output = {
        "experiment": "post_token_dispersion_predictive_evaluation",
        "question_unit": "one independent question-level sample",
        "configurations": results,
        "paired_bootstrap_metric_differences": paired_bootstrap,
        "data_audit": {
            "questions": len(question_ids),
            "correct": int(y.sum()),
            "incorrect": int((1 - y).sum()),
            "question_ids_match": True,
            "post_token": dispersion_audit,
            "all_features_finite": True,
        },
        "settings": {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "outer_repeats": outer_repeats,
            "shuffle": True,
            "random_state": seed,
            "regularization_grid": list(regularization_grid),
            "scaler": "StandardScaler inside Pipeline",
            "classifier": "LogisticRegression solver=lbfgs max_iter=1000",
            "selection_metric": "inner-fold AUROC",
            "uncertainty": "1 - predicted probability of correctness",
            "post_token_dispersion_arithmetic": "float64",
            "bootstrap_resamples": bootstrap_resamples,
        },
    }
    output_json.write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report_lines = [
        "# Post-Token Dispersion Predictive Evaluation",
        "",
        "| Configuration | AUROC | AURAC | Spearman | Accuracy | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        report_lines.append(
            f"| {name} | {result['auroc_incorrect']:.6f} | "
            f"{result['aurac']:.6f} | "
            f"{result['spearman_uncertainty_vs_correct']:.6f} | "
            f"{result['accuracy_at_0_5']:.6f} | {result['f1_at_0_5']:.6f} |"
        )
    report_lines.extend(
        [
            "",
            "## Paired difference",
            "",
            "Difference is extended configuration minus semantic + token entropy.",
            "",
            "```json",
            json.dumps(paired_bootstrap, indent=2),
            "```",
            "",
            "All preprocessing was fitted within training folds. The four "
            "configurations used identical outer and inner split seeds.",
        ]
    )
    output_report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved metrics to {output_metrics}")
    print(f"Saved predictions to {output_predictions}")
    print(f"Saved results to {output_json}")
    print(f"Saved report to {output_report}")


if __name__ == "__main__":
    main()
