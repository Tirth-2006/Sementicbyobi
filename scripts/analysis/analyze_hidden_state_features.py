"""Describe hidden-state feature scale and pooling similarity by index."""
import argparse
import json
from pathlib import Path

import numpy as np


POOLING = ("first", "last", "mean", "max")
REPORT_SECTION_START = "## Hidden-state index and pooling characterization"
REPORT_SECTION_END = "## End hidden-state index characterization"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args(argv)
    metadata_path = args.metadata or args.features.with_name(
        f"{args.features.stem.removesuffix('_hidden_state_features')}"
        "_hidden_state_metadata.json"
    )
    output_path = args.output or args.features.with_name(
        f"{args.features.stem}_analysis.json"
    )
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    legacy_archive = args.features.suffix == ".npz"
    if legacy_archive:
        data = np.load(args.features, allow_pickle=False)
        features = data["features"]
        answer_question_ids = data["question_id"].astype(str)
        question_indices = {
            question_id: np.flatnonzero(answer_question_ids == question_id)
            for question_id in sorted(set(answer_question_ids))
        }
    else:
        features = np.load(args.features, mmap_mode="r", allow_pickle=False)
        question_ids = np.load(
            args.features.parent / "question_ids.npy", allow_pickle=False
        ).astype(str)
        answer_counts = np.load(
            args.features.parent / "answer_counts.npy", allow_pickle=False
        )
        if (
            question_ids.ndim != 1
            or answer_counts.ndim != 1
            or len(question_ids) != len(answer_counts)
            or np.any(answer_counts <= 0)
            or int(answer_counts.sum()) != features.shape[0]
        ):
            raise ValueError("Question IDs and answer counts do not match features")
        offsets = np.concatenate(([0], np.cumsum(answer_counts)))
        question_indices = {
            question_id: slice(int(offsets[index]), int(offsets[index + 1]))
            for index, question_id in enumerate(question_ids)
        }
    if (
        features.ndim != 4
        or features.shape[2] != len(POOLING)
        or features.shape[0] == 0
    ):
        raise ValueError(f"Unexpected feature array shape: {features.shape}")

    hidden_state_index_count = features.shape[1]
    answer_count = features.shape[0]
    sum_norms = np.zeros((hidden_state_index_count, len(POOLING)), dtype=np.float64)
    sum_squared_norms = np.zeros_like(sum_norms)
    for start in range(0, answer_count, args.chunk_size):
        batch = np.asarray(
            features[start : start + args.chunk_size], dtype=np.float32
        )
        norms = np.linalg.norm(batch, axis=-1)
        sum_norms += norms.sum(axis=0)
        sum_squared_norms += np.square(norms).sum(axis=0)
    mean_norms = sum_norms / answer_count
    std_norms = np.sqrt(
        np.maximum(sum_squared_norms / answer_count - np.square(mean_norms), 0.0)
    )

    dispersion_sums = np.zeros_like(mean_norms)
    dispersion_counts = np.zeros_like(mean_norms)
    for indices in question_indices.values():
        question_features = np.asarray(features[indices], dtype=np.float32)
        question_means = question_features.mean(axis=0)
        deviations = np.linalg.norm(question_features - question_means, axis=-1)
        dispersion_sums += deviations.sum(axis=0)
        dispersion_counts += deviations.shape[0]
    dispersion = dispersion_sums / dispersion_counts

    cosine_sums = {
        f"{left}_vs_{right}": np.zeros(hidden_state_index_count, dtype=np.float64)
        for left_index, left in enumerate(POOLING)
        for right in POOLING[left_index + 1 :]
    }
    for start in range(0, answer_count, args.chunk_size):
        batch = np.asarray(
            features[start : start + args.chunk_size], dtype=np.float32
        )
        for left_index, left in enumerate(POOLING):
            for right_index in range(left_index + 1, len(POOLING)):
                right = POOLING[right_index]
                left_values = batch[:, :, left_index]
                right_values = batch[:, :, right_index]
                numerator = np.sum(left_values * right_values, axis=-1)
                denominator = np.linalg.norm(left_values, axis=-1) * np.linalg.norm(
                    right_values, axis=-1
                )
                cosine_sums[f"{left}_vs_{right}"] += (
                    numerator / np.maximum(denominator, 1e-12)
                ).sum(axis=0)
    cosine_similarity = {
        pair: (values / answer_count).tolist()
        for pair, values in cosine_sums.items()
    }

    result = {
        "feature_file": str(args.features),
        "question_count": len(question_indices),
        "answer_count": answer_count,
        "pooling_strategies": list(POOLING),
        "hidden_state_index_count": hidden_state_index_count,
        "mean_l2_norm_by_hidden_state_index_pooling": mean_norms.tolist(),
        "std_l2_norm_by_hidden_state_index_pooling": std_norms.tolist(),
        "mean_within_question_l2_dispersion_by_hidden_state_index_pooling": dispersion.tolist(),
        "mean_cosine_similarity_by_hidden_state_index": cosine_similarity,
        "interpretation": (
            "These are descriptive representation-scale and pooling-similarity "
            "statistics. They are not correctness-prediction results."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    report_path = args.report or Path(
        metadata.get("report_file", args.features.parent / "report.md")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = (
        report_path.read_text(encoding="utf-8").rstrip()
        if report_path.exists()
        else ""
    )
    if REPORT_SECTION_START in report:
        report = report.split(REPORT_SECTION_START, 1)[0].rstrip()
    report += f"\n\n{REPORT_SECTION_START}\n\n"
    report += (
        "The following summaries describe representation scale and agreement "
        "among pooling strategies; they are not predictive performance metrics.\n\n"
    )
    report += "| Hidden-state index | Mean norm first | last | mean | max | Mean within-question dispersion first | last | mean | max |\n"
    report += "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for layer in range(hidden_state_index_count):
        report += (
            f"| {layer} | "
            + " | ".join(f"{mean_norms[layer, p]:.4f}" for p in range(4))
            + " | "
            + " | ".join(f"{dispersion[layer, p]:.4f}" for p in range(4))
            + " |\n"
        )
    report += "\nMean cosine similarity between pooling strategies by hidden-state index:\n\n"
    report += "| Hidden-state index | first-last | first-mean | first-max | last-mean | last-max | mean-max |\n"
    report += "|---:|---:|---:|---:|---:|---:|---:|\n"
    pairs = tuple(cosine_similarity)
    for layer in range(hidden_state_index_count):
        report += f"| {layer} | " + " | ".join(
            f"{cosine_similarity[pair][layer]:.4f}" for pair in pairs
        ) + " |\n"
    report += (
        f"\n{metadata.get('layer_index_convention', 'Layer indices follow the model metadata.')} "
        "Large norm or cosine differences characterize the representations but "
        "do not establish usefulness for correctness prediction. A future probe "
        "evaluation must use question-grouped cross-validation."
        f"\n\n{REPORT_SECTION_END}\n"
    )
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved descriptive analysis to {output_path}")
    print(f"Updated report: {report_path}")
    print(
        "Highest mean-norm layer/pooling: "
        f"{np.unravel_index(np.argmax(mean_norms), mean_norms.shape)}"
    )


if __name__ == "__main__":
    main()
