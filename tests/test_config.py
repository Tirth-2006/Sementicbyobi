import dataclasses
from pathlib import Path

import pytest

from uncertainty.config import (
    DEFAULT_CONFIG_PATH,
    MODEL_DIR_ENV_VAR,
    ExperimentConfig,
    ModelConfig,
    get_default_config,
    load_yaml_config,
    resolve_model_dir,
)


@pytest.fixture
def model_dir(tmp_path):
    path = tmp_path / "Qwen3-1.7B"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


def test_no_hardcoded_default_model_directory():
    assert ModelConfig().model_dir is None


def test_unset_model_dir_fails_with_clear_message(monkeypatch):
    monkeypatch.delenv(MODEL_DIR_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=MODEL_DIR_ENV_VAR):
        resolve_model_dir()


def test_env_var_is_used(monkeypatch, model_dir):
    monkeypatch.setenv(MODEL_DIR_ENV_VAR, str(model_dir))
    assert resolve_model_dir() == model_dir


def test_explicit_argument_beats_env_var(monkeypatch, model_dir, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text("{}")
    monkeypatch.setenv(MODEL_DIR_ENV_VAR, str(model_dir))
    assert resolve_model_dir(other) == other


def test_missing_directory_and_missing_config_fail(monkeypatch, tmp_path):
    monkeypatch.delenv(MODEL_DIR_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_model_dir(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_model_dir(empty)


def test_model_config_resolves_through_env(monkeypatch, model_dir):
    monkeypatch.setenv(MODEL_DIR_ENV_VAR, str(model_dir))
    assert ModelConfig().resolved_model_dir() == model_dir


@pytest.mark.parametrize("quantization", ["none", "8bit", "4bit", "4bit_nf4_double"])
def test_model_config_accepts_supported_load_modes(quantization):
    config = ModelConfig(quantization=quantization, compute_dtype="bfloat16")
    assert config.quantization == quantization
    assert config.compute_dtype == "bfloat16"


def test_model_config_rejects_unknown_load_modes():
    with pytest.raises(ValueError, match="quantization"):
        ModelConfig(quantization="2bit")
    with pytest.raises(ValueError, match="compute_dtype"):
        ModelConfig(compute_dtype="bf16")


def test_default_config_values_match_documented_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ExperimentConfig creates its output dir
    config = get_default_config()
    assert config.generation.temperature_high == 1.0
    assert config.generation.temperature_low == 0.1
    assert config.generation.num_generations == 10
    assert config.data.num_questions == 100
    assert config.data.num_few_shot == 5
    assert config.data.nested_sample_prefix_size == 100
    settings = load_yaml_config(DEFAULT_CONFIG_PATH)["evaluation"]
    assert (settings["outer_folds"], settings["inner_folds"]) == (5, 5)
    assert settings["outer_repeats"] == 5


@pytest.mark.parametrize(
    ("filename", "num_questions", "folds", "repeats"),
    [
        ("qwen3_triviaqa.yaml", 100, 2, 1),
        ("hidden_state_probes.yaml", 100, 5, 5),
    ],
)
def test_experiment_presets_load_with_intended_cv(
    filename, num_questions, folds, repeats, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    preset_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiments"
        / filename
    )
    config = ExperimentConfig.load(str(preset_path))
    settings = load_yaml_config(preset_path)["evaluation"]

    assert config.data.num_questions == num_questions
    assert settings["outer_folds"] == settings["inner_folds"] == folds
    assert settings["outer_repeats"] == repeats
    if filename == "hidden_state_probes.yaml":
        assert load_yaml_config(preset_path)["hidden_states"]["index"] == -1


def test_config_round_trip_has_no_absolute_user_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = get_default_config()
    path = tmp_path / "config.json"
    config.save(str(path))
    loaded = ExperimentConfig.load(str(path))
    assert dataclasses.asdict(loaded.model) == dataclasses.asdict(config.model)
    text = path.read_text()
    assert "Users" not in text and "C:\\\\" not in text


def test_shared_yaml_config_loads_experiment_parameters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(
        "model:\n"
        "  name: custom-model\n"
        "generation:\n"
        "  num_generations: 3\n"
        "data:\n"
        "  dataset: trivia_qa\n"
        "  num_questions: 7\n"
        "  few_shot_examples: 2\n"
        "  random_seed: 123\n",
        encoding="utf-8",
    )

    config = ExperimentConfig.load(str(config_path))

    assert config.model.model_name == "custom-model"
    assert config.generation.num_generations == 3
    assert config.data.dataset_name == "trivia_qa"
    assert config.data.num_questions == 7
    assert config.data.num_few_shot == 2
    assert config.data.random_seed == 123
