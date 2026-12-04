"""Configuration management for semantic entropy experiments."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json
import os

MODEL_DIR_ENV_VAR = "UNCERTAINTY_MODEL_DIR"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_yaml_config(filepath: str | os.PathLike) -> dict:
    """Load a YAML experiment configuration and validate its top-level shape."""
    import yaml

    try:
        with Path(filepath).open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration {filepath}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must contain a YAML object: {filepath}")
    return data


def get_evaluation_setting(name: str):
    """Return one required evaluation setting from the shared YAML config."""
    settings = load_yaml_config(DEFAULT_CONFIG_PATH).get("evaluation")
    if not isinstance(settings, dict) or name not in settings:
        raise ValueError(f"Missing evaluation setting: {name}")
    return settings[name]


def resolve_model_dir(model_dir: Optional[str | os.PathLike] = None) -> Path:
    """Return a validated local model directory.

    Resolution order: the explicit ``model_dir`` argument, then the
    ``UNCERTAINTY_MODEL_DIR`` environment variable. There is deliberately no
    machine-specific default. A clear error is raised when the location is
    unset or does not look like a Hugging Face model directory.
    """
    candidate = model_dir if model_dir else os.environ.get(MODEL_DIR_ENV_VAR)
    if not candidate:
        raise RuntimeError(
            "No model directory configured. Set the "
            f"{MODEL_DIR_ENV_VAR} environment variable (or pass model_dir) "
            "to a local Hugging Face model directory containing config.json."
        )
    path = Path(candidate).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {path}")
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"Model directory {path} does not contain config.json; "
            f"check {MODEL_DIR_ENV_VAR}."
        )
    return path


@dataclass
class ModelConfig:
    """Model configuration.

    ``model_dir`` is optional here; call :meth:`resolved_model_dir` to apply the
    environment-variable fallback and validate the location.
    """
    model_name: str = "local-causal-lm"
    model_dir: Optional[str] = None
    quantization: str = "4bit_nf4_double"
    compute_dtype: str = "float16"
    device_map: str = "auto"
    revision: Optional[str] = None

    def __post_init__(self):
        if self.quantization not in {
            "none",
            "8bit",
            "4bit",
            "4bit_nf4_double",
        }:
            raise ValueError(
                "quantization must be one of: none, 8bit, 4bit, 4bit_nf4_double"
            )
        if self.compute_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(
                "compute_dtype must be one of: float16, bfloat16, float32"
            )

    def resolved_model_dir(self) -> Path:
        """Return the validated model directory (argument, then env var)."""
        return resolve_model_dir(self.model_dir)


@dataclass
class GenerationConfig:
    """Generation parameters."""
    # Low-temperature generation for accuracy baseline
    temperature_low: float = 0.1

    # High-temperature sampling for semantic entropy
    temperature_high: float = 1.0
    top_p: float = 0.8
    top_k: int = 20

    # Number of generations
    num_generations: int = 10

    # Token limits
    max_new_tokens: int = 64

    # Sampling. ``do_sample`` is honoured by the generator (sampling happens only
    # when it is true AND the temperature is > 0; otherwise decoding is greedy).
    do_sample: bool = True


@dataclass
class DataConfig:
    """Dataset configuration."""
    num_questions: int
    dataset_name: str = "trivia_qa"
    num_few_shot: int = 5
    random_seed: int = 42
    split: str = "validation"
    nested_sample_prefix_size: int = 100

    def __post_init__(self):
        if type(self.num_questions) is not int or self.num_questions < 1:
            raise ValueError("num_questions must be a positive integer")
        if type(self.num_few_shot) is not int or self.num_few_shot < 0:
            raise ValueError("num_few_shot must be a non-negative integer")
        if (
            type(self.nested_sample_prefix_size) is not int
            or self.nested_sample_prefix_size < 1
        ):
            raise ValueError("nested_sample_prefix_size must be a positive integer")
        if self.split != "validation":
            raise ValueError(
                "Only the TriviaQA validation split is currently supported"
            )


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    model: ModelConfig
    generation: GenerationConfig
    data: DataConfig
    output_dir: str = "results"

    def __post_init__(self):
        """Ensure output directory exists."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self):
        """Convert to dictionary."""
        return {
            'model': asdict(self.model),
            'generation': asdict(self.generation),
            'data': asdict(self.data),
            'output_dir': self.output_dir
        }

    def save(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON or the shared YAML experiment config."""
        if Path(filepath).suffix.lower() in {".yaml", ".yml"}:
            data = load_yaml_config(filepath)
            model_data = dict(data.get("model", {}))
            if "name" in model_data:
                model_data["model_name"] = model_data.pop("name")
            generation_data = dict(data.get("generation", {}))
            data_config = dict(data.get("data", {}))
            if "dataset" in data_config:
                data_config["dataset_name"] = data_config.pop("dataset")
            if "few_shot_examples" in data_config:
                data_config["num_few_shot"] = data_config.pop("few_shot_examples")
            return cls(
                model=ModelConfig(**model_data),
                generation=GenerationConfig(**generation_data),
                data=DataConfig(**data_config),
                output_dir=data.get("output_dir", "results"),
            )
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(
            model=ModelConfig(**data['model']),
            generation=GenerationConfig(**data['generation']),
            data=DataConfig(**data['data']),
            output_dir=data['output_dir']
        )


def get_default_config() -> ExperimentConfig:
    """Get default experiment configuration."""
    return ExperimentConfig.load(str(DEFAULT_CONFIG_PATH))
