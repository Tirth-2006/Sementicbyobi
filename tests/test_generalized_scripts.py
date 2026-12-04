import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analysis.prepare_auroc_dataset import prepare_rows
from scripts.analysis import analyze_hidden_state_features
from scripts.evaluation.evaluate_auroc import load_observations
from scripts.data import generate_data
from uncertainty.config import (
    DataConfig,
    ExperimentConfig,
    GenerationConfig,
    ModelConfig,
)
from uncertainty.generation.generator import CausalLMGenerator
from uncertainty.hidden_states.extraction import extract_record


@pytest.mark.parametrize("question_count", [7, 250])
def test_auroc_helpers_accept_variable_question_counts(
    tmp_path: Path, question_count: int
) -> None:
    clusters = {
        "questions": {
            f"q{index}": {"entropy_nats": index / question_count}
            for index in range(question_count)
        }
    }
    correctness = {
        "questions": [
            {
                "question_id": question_id,
                "correct": int(index % 2 == 0),
                "low_temp_response": f"answer-{index}",
                "question": f"question-{index}",
            }
            for index, question_id in enumerate(clusters["questions"])
        ]
    }

    rows = prepare_rows(clusters, correctness)
    csv_path = tmp_path / "variable.csv"
    csv_path.write_text(
        "question_id,entropy_nats,correct\n" + "".join(
            f"q{index},{index / question_count},{int(index % 2 == 0)}\n"
            for index in range(question_count)
        ),
        encoding="utf-8",
    )
    entropy, labels = load_observations(csv_path)

    assert len(rows) == question_count
    assert len(entropy) == question_count
    assert len(labels) == question_count
    assert labels.sum() == (question_count + 1) // 2


def test_triviaqa_validation_samples_are_prefix_nested_for_fixed_seed() -> None:
    pytest.importorskip("datasets")
    from uncertainty.data.data_loader import TriviaQALoader

    def example(index: int) -> dict:
        return {
            "question_id": f"q{index:05d}",
            "question": f"question-{index}",
            "answer": {"value": f"answer-{index}", "aliases": []},
        }

    training = [example(index) for index in range(20)]
    validation = [example(index + 20) for index in range(6000)]
    samples = {}
    for question_count in (100, 250, 1000, 5000):
        loader = TriviaQALoader(seed=42)
        loader.train_data = training
        loader.val_data = validation
        loader.select_few_shot_examples(num_examples=5)
        samples[question_count] = [
            item["id"] for item in loader.get_validation_examples(question_count)
        ]

    for question_count in (250, 1000, 5000):
        assert samples[100] == samples[question_count][:100]
    assert samples[250] == samples[5000][:250]


def test_unsupported_dataset_name_fails_with_clear_error() -> None:
    pytest.importorskip("datasets")
    from uncertainty.data.data_loader import load_dataset_by_name

    with pytest.raises(
        NotImplementedError,
        match="Dataset 'squad' not yet implemented",
    ):
        load_dataset_by_name("squad")


def test_generation_rejects_few_shot_overlap_with_evaluation_ids(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = ExperimentConfig(
        model=ModelConfig(model_name="test-model"),
        generation=GenerationConfig(num_generations=1),
        data=DataConfig(num_questions=1, num_few_shot=1),
        output_dir=str(tmp_path),
    )
    overlapping_example = {
        "id": "shared-id",
        "question": "question",
        "context": None,
        "answers": {"text": ["answer"]},
    }

    class FakeDataset:
        def select_few_shot_examples(self, num_examples):
            return [0], [overlapping_example]

        def get_validation_examples(self, num_examples):
            return [overlapping_example]

    class FakePromptBuilder:
        def build_few_shot_prompt(self, _examples):
            return "few-shot"

    monkeypatch.setattr(
        generate_data,
        "load_dataset_by_name",
        lambda *_args, **_kwargs: FakeDataset(),
    )
    monkeypatch.setattr(
        generate_data,
        "create_prompt_builder",
        lambda **_kwargs: FakePromptBuilder(),
    )

    with pytest.raises(
        ValueError,
        match="Few-shot questions overlap the evaluation set",
    ):
        generate_data.generate_dataset(
            config,
            output_path=tmp_path / "overlap.json",
        )


@pytest.mark.parametrize("question_count", [7, 250])
def test_generation_checkpoints_and_streams_variable_question_counts(
    tmp_path: Path,
    monkeypatch,
    question_count: int,
) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    config = ExperimentConfig(
        model=ModelConfig(model_name="test-model", model_dir=str(model_dir)),
        generation=GenerationConfig(num_generations=2),
        data=DataConfig(num_questions=question_count, num_few_shot=1),
        output_dir=str(tmp_path),
    )
    examples = [
        {
            "id": f"q{index:04d}",
            "question": f"question-{index}",
            "context": None,
            "answers": {"text": [f"answer-{index}"]},
        }
        for index in reversed(range(question_count))
    ]

    class FakeDataset:
        def select_few_shot_examples(self, num_examples):
            return [0], [{"id": "few-shot-id", "question": "few-shot"}]

        def get_validation_examples(self, num_examples):
            return examples[:num_examples]

    class FakePromptBuilder:
        def build_few_shot_prompt(self, _examples):
            return "few-shot prompt"

        def build_query_prompt(self, prompt, question, context):
            return f"{prompt} {question} {context}"

    generator_instances = []

    class FakeGenerator:
        def __init__(self, _model_config):
            generator_instances.append(self)
            self.model = SimpleNamespace(
                _uncertainty_load_metadata={
                    "quantization": "4bit_nf4_double",
                    "compute_dtype": "float16",
                    "device_map": "auto",
                }
            )

        def generate_multiple(self, prompt, gen_config):
            import torch

            return {
                "low_temp": {
                    "response": f"{prompt} {torch.rand(()).item()}",
                    "temperature": 0.1,
                },
                "high_temp": {
                    "responses": [
                        {
                            "index": index,
                            "response": f"response-{torch.rand(()).item()}",
                        }
                        for index in range(gen_config.num_generations)
                    ],
                    "temperature": 1.0,
                    "num_generations": gen_config.num_generations,
                },
            }

        def get_gpu_memory_mb(self):
            return 0.0

    monkeypatch.setattr(
        generate_data,
        "load_dataset_by_name",
        lambda *_args, **_kwargs: FakeDataset(),
    )
    monkeypatch.setattr(
        generate_data, "create_prompt_builder", lambda **_kwargs: FakePromptBuilder()
    )
    monkeypatch.setattr(generate_data, "CausalLMGenerator", FakeGenerator)

    output_path = generate_data.generate_dataset(config)
    assert output_path.parent.parent.name == str(question_count)
    assert output_path.parent.parent.parent.name == "trivia_qa"
    assert output_path.parent.parent.parent.parent.name == "test-model"
    generated = json.loads(output_path.read_text(encoding="utf-8"))
    expected_ids = [f"q{index:04d}" for index in reversed(range(question_count))]
    assert list(generated["generations"]) == expected_ids
    assert generated["metadata"]["num_questions"] == question_count
    assert generated["metadata"]["question_ids"] == expected_ids
    assert generated["metadata"]["few_shot_question_ids"] == ["few-shot-id"]
    assert not set(expected_ids).intersection(
        generated["metadata"]["few_shot_question_ids"]
    )
    assert generated["metadata"]["num_answers"] == 2 * question_count
    assert generated["metadata"]["config_hash"] == output_path.parent.name
    manifest = json.loads(
        (output_path.parent / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["configuration"]["data"]["num_questions"] == question_count
    assert "pinned_hf_revision" in manifest["model"]
    assert "packages" in manifest["environment"]
    assert "git_commit" in manifest
    assert len(generator_instances) == 1

    generate_data.generate_dataset(config, resume=True, output_path=output_path)
    assert len(generator_instances) == 1

    relocated_model_dir = tmp_path / "relocated" / "local-model"
    relocated_model_dir.mkdir(parents=True)
    (relocated_model_dir / "config.json").write_text("{}", encoding="utf-8")
    relocated_config = ExperimentConfig(
        model=ModelConfig(
            model_name="test-model", model_dir=str(relocated_model_dir)
        ),
        generation=GenerationConfig(num_generations=2),
        data=DataConfig(num_questions=question_count, num_few_shot=1),
        output_dir=str(tmp_path),
    )
    assert (
        generate_data.generate_dataset(relocated_config, resume=True)
        == output_path
    )

    repeated_config = ExperimentConfig(
        model=ModelConfig(model_name="test-model", model_dir=str(model_dir)),
        generation=GenerationConfig(num_generations=2),
        data=DataConfig(num_questions=question_count, num_few_shot=1),
        output_dir=str(tmp_path / "repeated-run"),
    )
    repeated_output = generate_data.generate_dataset(repeated_config)
    repeated = json.loads(repeated_output.read_text(encoding="utf-8"))
    assert repeated["generations"] == generated["generations"]
    assert len(generator_instances) == 2


def test_generation_reports_and_rejects_short_dataset(
    tmp_path: Path, monkeypatch
) -> None:
    config = ExperimentConfig(
        model=ModelConfig(model_name="test-model"),
        generation=GenerationConfig(num_generations=1),
        data=DataConfig(num_questions=2, num_few_shot=1),
        output_dir=str(tmp_path),
    )

    class FakeDataset:
        def select_few_shot_examples(self, num_examples):
            return [0], [{"id": "few-shot-id", "question": "few-shot"}]

        def get_validation_examples(self, num_examples):
            return [
                {
                    "id": "only-one",
                    "question": "question",
                    "context": None,
                    "answers": {"text": ["answer"]},
                }
            ]

    monkeypatch.setattr(
        generate_data,
        "load_dataset_by_name",
        lambda *_args, **_kwargs: FakeDataset(),
    )
    monkeypatch.setattr(
        generate_data,
        "create_prompt_builder",
        lambda **_kwargs: type(
            "PromptBuilder",
            (),
            {
                "build_few_shot_prompt": lambda _self, _examples: "few-shot",
                "build_query_prompt": lambda _self, prompt, question, _context: (
                    f"{prompt} {question}"
                ),
            },
        )(),
    )

    output_path = tmp_path / "short.json"
    with pytest.raises(ValueError, match="requested 2"):
        generate_data.generate_dataset(config, output_path=output_path)

    report = json.loads(
        (tmp_path / "short_drop_report.json").read_text(encoding="utf-8")
    )
    assert report["requested_question_count"] == 2
    assert report["selected_question_count"] == 1
    assert report["missing_question_count"] == 1


def test_hidden_state_analysis_reads_mapped_features_and_variable_dimensions(
    tmp_path: Path,
) -> None:
    features_path = tmp_path / "answer_features.npy"
    features = np.lib.format.open_memmap(
        features_path, mode="w+", dtype="float16", shape=(3, 2, 4, 3)
    )
    features[:] = 1
    features[1] = 2
    features[2] = 4
    features.flush()
    np.save(tmp_path / "question_ids.npy", np.array(["q1", "q2"]))
    np.save(tmp_path / "answer_counts.npy", np.array([1, 2]))
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({"layer_index_convention": "Model-specific dynamic layers"}),
        encoding="utf-8",
    )
    result_path = tmp_path / "analysis.json"
    report_path = tmp_path / "report.md"

    analyze_hidden_state_features.main(
        [
            "--features",
            str(features_path),
            "--metadata",
            str(metadata_path),
            "--output",
            str(result_path),
            "--report",
            str(report_path),
            "--chunk-size",
            "2",
        ]
    )

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["question_count"] == 2
    assert result["answer_count"] == 3
    assert result["hidden_state_index_count"] == 2
    assert "Model-specific dynamic layers" in report_path.read_text(encoding="utf-8")


def test_generation_places_inputs_on_model_embedding_device() -> None:
    import torch

    class FakeEncoding(dict):
        def to(self, device):
            self["input_ids"] = self["input_ids"].to(device)
            return self

    class FakeTokenizer:
        eos_token_id = 0

        def __call__(self, _prompt, return_tensors):
            assert return_tensors == "pt"
            return FakeEncoding(input_ids=torch.tensor([[1, 2]]))

        def decode(self, _answer_ids, skip_special_tokens):
            assert skip_special_tokens
            return "answer"

    class FakeModel:
        def get_input_embeddings(self):
            return type("Embedding", (), {"weight": torch.empty(0)})()

        def generate(self, input_ids, **kwargs):
            assert input_ids.device.type == "cpu"
            return torch.cat((input_ids, torch.tensor([[3]])), dim=1)

    generator = CausalLMGenerator.__new__(CausalLMGenerator)
    generator.model = FakeModel()
    generator.tokenizer = FakeTokenizer()

    assert generator.generate_single("prompt", temperature=0) == "answer"


def test_hidden_state_extraction_uses_runtime_layer_and_hidden_dimensions():
    import torch

    class FakeTokenizer:
        def __call__(self, _text, **_kwargs):
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "offset_mapping": torch.tensor([[[0, 2], [2, 3]]]),
            }

    class FakeModel:
        config = type(
            "Config", (), {"num_hidden_layers": 2, "hidden_size": 7}
        )()

        def parameters(self):
            return iter((torch.empty(0),))

        def __call__(self, **_kwargs):
            states = tuple(
                torch.full((1, 2, 7), float(layer_index))
                for layer_index in range(3)
            )
            return type("Output", (), {"hidden_states": states})()

    features, positions, token_count = extract_record(
        FakeModel(), FakeTokenizer(), "Q:", "A"
    )
    assert features.shape == (3, 4, 7)
    assert positions == [1]
    assert token_count == 2


def test_hidden_state_extraction_rejects_non_finite_model_states():
    import torch

    class FakeTokenizer:
        def __call__(self, _text, **_kwargs):
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "offset_mapping": torch.tensor([[[0, 2], [2, 3]]]),
            }

    class FakeModel:
        def parameters(self):
            return iter((torch.empty(0),))

        def __call__(self, **_kwargs):
            states = (torch.full((1, 2, 3), float("nan")),)
            return type("Output", (), {"hidden_states": states})()

    with pytest.raises(ValueError, match="non-finite"):
        extract_record(FakeModel(), FakeTokenizer(), "Q:", "A")


def test_generation_resumes_after_a_partial_run(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    config = ExperimentConfig(
        model=ModelConfig(model_name="test-model", model_dir=str(model_dir)),
        generation=GenerationConfig(num_generations=1),
        data=DataConfig(num_questions=3, num_few_shot=1),
        output_dir=str(tmp_path),
    )
    examples = [
        {
            "id": f"q{index}",
            "question": f"question-{index}",
            "context": None,
            "answers": {"text": [f"answer-{index}"]},
        }
        for index in range(3)
    ]

    class FakeDataset:
        def select_few_shot_examples(self, num_examples):
            assert num_examples == 1
            return [0], [{"id": "few-shot-id", "question": "few-shot"}]

        def get_validation_examples(self, num_examples):
            return examples[:num_examples]

    class FakePromptBuilder:
        def build_few_shot_prompt(self, _examples):
            return "few-shot"

        def build_query_prompt(self, prompt, question, _context):
            return f"{prompt} {question}"

    class FakeGenerator:
        def __init__(self, fail_on_call=None):
            self.calls = 0
            self.fail_on_call = fail_on_call
            self.model = SimpleNamespace(
                _uncertainty_load_metadata={
                    "quantization": "4bit_nf4_double",
                    "compute_dtype": "float16",
                    "device_map": "auto",
                }
            )

        def generate_multiple(self, prompt, gen_config):
            assert prompt
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise RuntimeError("interrupted run")
            return {
                "low_temp": {"response": "low"},
                "high_temp": {
                    "responses": [
                        {"index": 0, "response": "high"}
                        for _ in range(gen_config.num_generations)
                    ]
                },
            }

        def get_gpu_memory_mb(self):
            return 0

    instances = []

    def create_generator(_config):
        instance = FakeGenerator(fail_on_call=2 if not instances else None)
        instances.append(instance)
        return instance

    monkeypatch.setattr(
        generate_data,
        "load_dataset_by_name",
        lambda *_args, **_kwargs: FakeDataset(),
    )
    monkeypatch.setattr(
        generate_data, "create_prompt_builder", lambda **_kwargs: FakePromptBuilder()
    )
    monkeypatch.setattr(generate_data, "CausalLMGenerator", create_generator)

    output_path = tmp_path / "partial.json"
    with pytest.raises(RuntimeError, match="interrupted"):
        generate_data.generate_dataset(config, output_path=output_path)
    assert json.loads(
        output_path.with_name(output_path.name + ".checkpoint.json").read_text(
            encoding="utf-8"
        )
    )["completed_question_indices"] == [0]

    generate_data.generate_dataset(config, resume=True, output_path=output_path)
    assert instances[0].calls == 2
    assert instances[1].calls == 2
    assert len(json.loads(output_path.read_text(encoding="utf-8"))["generations"]) == 3
