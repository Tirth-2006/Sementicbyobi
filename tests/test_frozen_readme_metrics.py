import json
import os
from pathlib import Path

import pytest

from scripts.evaluation import evaluate_auroc
from scripts.token_entropy import evaluate_token_entropy


BASELINE_DIR = Path(os.environ.get("UNCERTAINTY_BASELINE_DIR", "data/generated"))
BASELINE_PREFIX = "trivia_qa_qwen3_20261024_162539"


def test_frozen_qwen_pipeline_matches_readme_metrics(
    tmp_path: Path,
) -> None:
    semantic_input = BASELINE_DIR / f"{BASELINE_PREFIX}_auroc_dataset.csv"
    token_inputs = {
        "token-csv": BASELINE_DIR / f"{BASELINE_PREFIX}_token_entropy_question.csv",
        "token-json": BASELINE_DIR / f"{BASELINE_PREFIX}_token_entropy.json",
        "correctness": BASELINE_DIR / f"{BASELINE_PREFIX}_low_temp_correctness.json",
        "clusters": BASELINE_DIR / f"{BASELINE_PREFIX}_clusters.json",
    }
    required_inputs = [semantic_input, *token_inputs.values()]
    missing = [str(path) for path in required_inputs if not path.is_file()]
    if "UNCERTAINTY_BASELINE_DIR" not in os.environ and missing:
        pytest.skip(
            "Frozen post-generation artifacts are not present in this checkout; "
            "set UNCERTAINTY_BASELINE_DIR to run this regression"
        )
    assert not missing, (
        "The frozen 100-question regression requires the post-generation "
        f"artifacts; missing: {', '.join(missing)}"
    )

    test_config = tmp_path / "test-config.yaml"
    test_config.write_text(
        "evaluation:\n"
        "  metric_random_seed: 20261031\n"
        "  metric_bootstrap_resamples: 10\n"
        "  metric_random_simulations: 10\n",
        encoding="utf-8",
    )

    semantic_output = tmp_path / "semantic.json"
    evaluate_auroc.main(
        [
            "--input",
            str(semantic_input),
            "--output",
            str(semantic_output),
            "--config",
            str(test_config),
        ]
    )
    semantic = json.loads(semantic_output.read_text(encoding="utf-8"))
    assert semantic["n_questions"] == 100
    assert semantic["correct_answers"] == 27
    assert semantic["incorrect_answers"] == 73
    assert round(semantic["auroc"], 4) == 0.8415

    token_output = tmp_path / "token.json"
    evaluate_token_entropy.main(
        [
            "--token-csv",
            str(token_inputs["token-csv"]),
            "--token-json",
            str(token_inputs["token-json"]),
            "--correctness",
            str(token_inputs["correctness"]),
            "--clusters",
            str(token_inputs["clusters"]),
            "--output-json",
            str(token_output),
            "--output-csv",
            str(tmp_path / "token.csv"),
            "--output-report",
            str(tmp_path / "token.md"),
            "--config",
            str(test_config),
        ]
    )
    token = json.loads(token_output.read_text(encoding="utf-8"))
    assert token["metadata"]["n_questions"] == 100
    assert token["metadata"]["correct_answers"] == 27
    assert token["metadata"]["incorrect_answers"] == 73
    token_auroc = token["point_estimates"]["token_entropy"]["auroc_incorrect"]
    assert round(token_auroc, 4) == 0.8519
