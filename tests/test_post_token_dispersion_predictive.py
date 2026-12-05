import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluation import evaluate_hidden_state_predictive as base
from scripts.hidden_states import extract_hidden_state_features as predictor
from scripts.hidden_states import evaluate_post_token_dispersion_predictive as evaluator
from scripts.hidden_states import (
    evaluate_post_token_hidden_state_dispersion as post_extractor,
)
from scripts.hidden_states import evaluate_predictor_vs_post_token_dispersion as comparison
from scripts.hidden_states import evaluate_predictor_vs_post_token_dispersion as comparison
from uncertainty.hidden_states.checkpoint import QuestionCheckpoint, mean_rows


@pytest.mark.parametrize("storage", ["npz", "npy"])
def test_load_inputs_accepts_non_100_question_artifacts(tmp_path, storage):
    question_ids = [f"q{index}" for index in range(8)]
    labels = [0, 1] * 4
    hidden_indices = 2
    hidden_size = 3
    metadata_path = tmp_path / "metadata.json"
    features_path = tmp_path / f"features.{storage}"
    correctness_path = tmp_path / "correctness.json"
    token_path = tmp_path / "token.csv"
    semantic_path = tmp_path / "semantic.json"

    metadata_path.write_text(
        json.dumps(
            {
                "num_questions": len(question_ids),
                "num_hidden_state_indices": hidden_indices,
                "hidden_size": hidden_size,
                "pooling_strategies": list(base.EXPECTED_POOLING),
            }
        ),
        encoding="utf-8",
    )
    feature_array = np.zeros(
        (
            len(question_ids),
            hidden_indices,
            len(base.EXPECTED_POOLING),
            hidden_size,
        ),
        dtype=np.float32,
    )
    if storage == "npz":
        np.savez_compressed(
            features_path,
            features=feature_array,
            question_id=np.asarray(question_ids),
            correct=np.asarray(labels, dtype=np.int8),
        )
    else:
        np.save(features_path, feature_array)
        np.save(tmp_path / "question_ids.npy", np.asarray(question_ids))
        np.save(tmp_path / "question_correct.npy", np.asarray(labels, dtype=np.int8))
    correctness_path.write_text(
        json.dumps(
            {
                "questions": [
                    {"question_id": question_id, "correct": label}
                    for question_id, label in zip(question_ids, labels)
                ]
            }
        ),
        encoding="utf-8",
    )
    with token_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("question_id", "mean_token_entropy", "correct"))
        writer.writeheader()
        writer.writerows(
            {
                "question_id": question_id,
                "mean_token_entropy": "0.5",
                "correct": str(label),
            }
            for question_id, label in zip(question_ids, labels)
        )
    semantic_path.write_text(
        json.dumps(
            {
                "questions": {
                    question_id: {"entropy_nats": 0.25}
                    for question_id in question_ids
                }
            }
        ),
        encoding="utf-8",
    )

    loaded_ids, features, loaded_labels, semantic, token = base.load_inputs(
        features_path,
        metadata_path,
        correctness_path,
        token_path,
        semantic_path,
        minimum_class_count=4,
    )

    assert loaded_ids == question_ids
    assert features.shape[0] == len(question_ids)
    if storage == "npy":
        assert isinstance(features, np.memmap)
    np.testing.assert_array_equal(loaded_labels, labels)
    assert semantic.shape == token.shape == (len(question_ids),)


def test_load_post_token_dispersion_supports_variable_answer_counts(tmp_path):
    path = tmp_path / "post_token_features.npz"
    question_ids = np.asarray(["q0", "q1", "q1", "q2", "q2", "q2"])
    answer_indices = np.asarray([0, 0, 1, 0, 1, 2], dtype=np.int64)
    features = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 3.0], [0.0, 5.0]],
        dtype=np.float32,
    )
    np.savez_compressed(
        path,
        features=features,
        question_id=question_ids,
        answer_index=answer_indices,
    )
    dispersion, audit = evaluator.load_post_token_dispersion(
        ["q0", "q1", "q2"], path
    )

    np.testing.assert_allclose(dispersion, [0.0, 1.0, 4.0 / 3.0])
    assert audit["answer_shape"] == [6, 2]


def test_load_post_token_dispersion_rejects_noncontiguous_answer_indices(
    tmp_path
):
    path = tmp_path / "post_token_features.npz"
    np.savez_compressed(
        path,
        features=np.zeros((2, 3), dtype=np.float32),
        question_id=np.asarray(["q0", "q0"]),
        answer_index=np.asarray([0, 2], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="Invalid answer mapping"):
        evaluator.load_post_token_dispersion(["q0"], path)


def test_load_post_token_dispersion_reads_disk_backed_arrays(
    tmp_path,
):
    question_ids = ["q0", "q1"]
    feature_path = tmp_path / "answer_features.npy"
    np.save(
        feature_path,
        np.asarray([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]], dtype=np.float32),
    )
    np.save(tmp_path / "question_ids.npy", np.asarray(question_ids))
    np.save(tmp_path / "answer_counts.npy", np.asarray([1, 2], dtype=np.int64))
    np.save(tmp_path / "answer_indices.npy", np.asarray([0, 0, 1], dtype=np.int32))

    dispersion, _ = evaluator.load_post_token_dispersion(
        question_ids, feature_path
    )

    np.testing.assert_allclose(dispersion, [0.0, 1.0])


def test_comparison_dispersion_reads_disk_backed_dynamic_shape(tmp_path):
    question_ids = ["q0", "q1"]
    feature_path = tmp_path / "answer_features.npy"
    values = np.zeros((3, 2, 4, 3), dtype=np.float32)
    values[1, 1, 2] = [1.0, 0.0, 0.0]
    values[2, 1, 2] = [3.0, 0.0, 0.0]
    np.save(feature_path, values)
    np.save(tmp_path / "question_ids.npy", np.asarray(question_ids))
    np.save(tmp_path / "answer_counts.npy", np.asarray([1, 2], dtype=np.int64))
    np.save(tmp_path / "answer_indices.npy", np.asarray([0, 0, 1], dtype=np.int32))

    dispersion, _ = comparison.dispersion_from_npz(
        feature_path, question_ids, lambda array: array[:, 1, 2, :]
    )

    np.testing.assert_allclose(dispersion, [0.0, 1.0])


def test_question_checkpoint_resumes_only_matching_run(tmp_path):
    path = tmp_path / "checkpoint.json"
    initial = QuestionCheckpoint(path, ["q0", "q1"], {"model": "a"}, False)
    initial.mark_completed(0)

    resumed = QuestionCheckpoint(path, ["q0", "q1"], {"model": "a"}, True)
    assert resumed.is_completed(0)
    assert not resumed.is_completed(1)
    with pytest.raises(ValueError, match="do not match"):
        QuestionCheckpoint(path, ["q0", "q1"], {"model": "b"}, True)


def test_mean_rows_aggregates_memory_mapped_slices_in_chunks(tmp_path):
    path = tmp_path / "features.npy"
    mapped = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(5, 2)
    )
    mapped[:] = [[0, 2], [2, 4], [4, 6], [6, 8], [8, 10]]
    mapped.flush()

    np.testing.assert_allclose(mean_rows(mapped, 1, 5, chunk_size=2), [5, 7])


def test_extractors_checkpoint_each_question_and_resume(tmp_path, monkeypatch):
    generations = {}
    question_ids = [f"q{index}" for index in range(8)]
    labels = [0, 1] * 4
    for index, question_id in reversed(list(enumerate(question_ids))):
        response_count = 1 + index % 2
        generations[question_id] = {
            "question": f"Question {index}",
            "high_temp_generations": {
                "responses": [
                    {"response": f"answer-{index}-{answer_index}"}
                    for answer_index in range(response_count)
                ]
            },
        }
    generation_path = tmp_path / "generation.json"
    correctness_path = tmp_path / "correctness.json"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    generation_path.write_text(
        json.dumps(
            {
                "generations": generations,
                "metadata": {"few_shot_prompt": "Few-shot"},
            }
        ),
        encoding="utf-8",
    )
    correctness_path.write_text(
        json.dumps(
            {
                "questions": [
                    {"question_id": qid, "correct": label}
                    for qid, label in zip(question_ids, labels)
                ]
            }
        ),
        encoding="utf-8",
    )
    fake_model = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=2, hidden_size=5, _commit_hash="mock-revision"
        ),
        _uncertainty_load_metadata={
            "quantization": "4bit_nf4_double",
            "compute_dtype": "float16",
            "device_map": "auto",
        },
    )
    extraction_environment = {
        "python": "3.13.0",
        "platform": "test-platform",
        "packages": {
            "torch": "2.15.0+cu132",
            "transformers": "4.57.6",
            "bitsandbytes": "0.50.2",
        },
    }
    monkeypatch.setattr(
        predictor, "collect_environment", lambda: extraction_environment
    )
    monkeypatch.setattr(
        predictor,
        "load_model",
        lambda model_dir, **_kwargs: (object(), fake_model),
    )
    monkeypatch.setattr(
        predictor,
        "extract_record",
        lambda model, tokenizer, prompt, answer: (
            np.full((3, 4, 5), len(answer), dtype=np.float16),
            [1, 2],
            len(prompt) + len(answer),
        ),
    )
    shared_args = [
        "--generation-file",
        str(generation_path),
        "--correctness-file",
        str(correctness_path),
        "--model-dir",
        str(model_dir),
        "--model-name",
        "mock-model",
        "--output-dir",
        str(tmp_path / "outputs"),
    ]

    predictor.main(shared_args)
    predictor_dir = tmp_path / "outputs" / "mock-model" / "predictor"
    answer_memmap = np.load(
        predictor_dir / "answer_features.npy", mmap_mode="r"
    )
    assert isinstance(answer_memmap, np.memmap)
    expected_answer_count = sum(1 + index % 2 for index in range(8))
    assert answer_memmap.shape[0] == expected_answer_count
    assert np.load(predictor_dir / "question_ids.npy").astype(str).tolist() == question_ids
    assert len(json.loads((predictor_dir / "checkpoint.json").read_text())[
        "completed_question_indices"
    ]) == 8
    extraction_metadata = json.loads(
        (predictor_dir / "metadata.json").read_text(encoding="utf-8")
    )
    assert extraction_metadata["environment"] == extraction_environment
    monkeypatch.setattr(
        predictor,
        "extract_record",
        lambda *args: pytest.fail("completed questions should be skipped on resume"),
    )
    predictor.main(shared_args + ["--resume"])
    monkeypatch.setattr(
        predictor,
        "collect_environment",
        lambda: {
            **extraction_environment,
            "packages": {**extraction_environment["packages"], "torch": "changed"},
        },
    )
    with pytest.raises(ValueError, match="do not match"):
        predictor.main(shared_args + ["--resume"])

    del answer_memmap
    selected_state_indices = []

    def fake_extract_post_token_vector(
        model, tokenizer, prompt, answer, hidden_state_index
    ):
        selected_state_indices.append(hidden_state_index)
        return (
            np.asarray([len(answer), 0, 0, 0, 0], dtype=np.float32),
            [1],
            len(prompt) + len(answer),
        )

    monkeypatch.setattr(
        post_extractor,
        "extract_post_token_vector",
        fake_extract_post_token_vector,
    )
    hidden_state_config = tmp_path / "hidden-state-config.yaml"
    hidden_state_config.write_text("hidden_states:\n  index: 1\n", encoding="utf-8")
    evaluator_args = shared_args + ["--config", str(hidden_state_config)]
    post_extractor.main(evaluator_args)
    assert selected_state_indices == [1] * expected_answer_count
    post_token_dir = tmp_path / "outputs" / "mock-model" / "post_token"
    post_memmap = np.load(
        post_token_dir / "answer_features.npy", mmap_mode="r"
    )
    assert isinstance(post_memmap, np.memmap)
    assert post_memmap.shape[0] == expected_answer_count
    assert len(json.loads((post_token_dir / "checkpoint.json").read_text())[
        "completed_question_indices"
    ]) == 8
    monkeypatch.setattr(
        post_extractor,
        "extract_post_token_vector",
        lambda *args: pytest.fail("completed questions should be skipped on resume"),
    )
    post_extractor.main(evaluator_args + ["--resume"])
    del post_memmap

    token_path = tmp_path / "token.csv"
    with token_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=("question_id", "mean_token_entropy", "correct")
        )
        writer.writeheader()
        writer.writerows(
            {
                "question_id": qid,
                "mean_token_entropy": "0.5",
                "correct": str(label),
            }
            for qid, label in zip(question_ids, labels)
        )
    semantic_path = tmp_path / "semantic.json"
    semantic_path.write_text(
        json.dumps(
            {
                "questions": {
                    qid: {"entropy_nats": 0.25} for qid in question_ids
                }
            }
        ),
        encoding="utf-8",
    )
    cv_config = tmp_path / "legacy_test.yaml"
    cv_config.write_text(
        "evaluation:\n"
        "  random_seed: 20261106\n"
        "  outer_folds: 2\n"
        "  inner_folds: 2\n"
        "  outer_repeats: 1\n"
        "  regularization_grid: [0.1, 1.0]\n"
        "  classification_threshold: 0.5\n"
        "  metric_bootstrap_resamples: 1\n",
        encoding="utf-8",
    )
    nested_oof_settings = []

    def fake_nested_oof(features, y, **settings):
        nested_oof_settings.append(settings)
        return (
            np.linspace(0.2, 0.8, len(y)),
            np.asarray([0, 0, 0, 0, 1, 1, 1, 1]),
            [0.1, 1.0],
        )

    monkeypatch.setattr(base, "nested_oof", fake_nested_oof)
    evaluator.main(
        [
            "--hidden-features",
            str(predictor_dir / "question_features.npy"),
            "--hidden-metadata",
            str(predictor_dir / "metadata.json"),
            "--correctness-file",
            str(correctness_path),
            "--token-entropy-file",
            str(token_path),
            "--semantic-entropy-file",
            str(semantic_path),
            "--post-token-features",
            str(post_token_dir / "answer_features.npy"),
            "--output-dir",
            str(tmp_path / "evaluation"),
            "--output-prefix",
            "mock_model",
            "--config",
            str(cv_config),
            "--bootstrap-resamples",
            "1",
        ]
    )
    with (tmp_path / "evaluation" / "mock_model_oof_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        assert len(list(csv.DictReader(file))) == 4 * len(question_ids)
    post_token_results = json.loads(
        (tmp_path / "evaluation" / "mock_model.json").read_text(
            encoding="utf-8"
        )
    )
    assert post_token_results["settings"]["outer_folds"] == 2
    assert post_token_results["settings"]["inner_folds"] == 2
    assert post_token_results["settings"]["outer_repeats"] == 1
    comparison.main(
        [
            "--hidden-features",
            str(predictor_dir / "question_features.npy"),
            "--hidden-metadata",
            str(predictor_dir / "metadata.json"),
            "--correctness-file",
            str(correctness_path),
            "--token-entropy-file",
            str(token_path),
            "--semantic-entropy-file",
            str(semantic_path),
            "--predictor-answer-features",
            str(predictor_dir / "answer_features.npy"),
            "--post-token-answer-features",
            str(post_token_dir / "answer_features.npy"),
            "--output-dir",
            str(tmp_path / "comparison"),
            "--output-prefix",
            "mock_model",
            "--config",
            str(cv_config),
            "--bootstrap-resamples",
            "1",
        ]
    )
    with (tmp_path / "comparison" / "mock_model_oof.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        assert len(list(csv.DictReader(file))) == 3 * len(question_ids)
    comparison_results = json.loads(
        (tmp_path / "comparison" / "mock_model_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert comparison_results["settings"]["outer_folds"] == 2
    assert comparison_results["settings"]["inner_folds"] == 2
    assert comparison_results["settings"]["outer_repeats"] == 1
    assert len(nested_oof_settings) == 7
    assert all(
        settings["outer_folds"] == 2
        and settings["inner_folds"] == 2
        and settings["outer_repeats"] == 1
        for settings in nested_oof_settings
    )
