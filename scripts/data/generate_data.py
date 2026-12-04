"""Main script for generating semantic entropy dataset."""
import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from tqdm import tqdm

from uncertainty.config import DEFAULT_CONFIG_PATH, ExperimentConfig
from uncertainty.data.prompt_builder import create_prompt_builder
from uncertainty.generation.generator import CausalLMGenerator
from uncertainty.hidden_states.checkpoint import QuestionCheckpoint
from uncertainty.models import model_loading_metadata
from uncertainty.utils.run_manifest import configuration_hash, write_run_manifest

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_dataset_by_name(
    dataset_name: str,
    seed: int,
    nested_sample_prefix_size: int,
):
    """Load an implemented dataset without importing optional data packages at CLI import."""
    from uncertainty.data.data_loader import load_dataset_by_name as load_dataset

    return load_dataset(
        dataset_name,
        seed=seed,
        nested_sample_prefix_size=nested_sample_prefix_size,
    )


def seed_question_generation(seed: int, question_id: str) -> int:
    """Seed each question independently so checkpoint resumes reproduce outputs."""
    import torch

    digest = hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).digest()
    question_seed = int.from_bytes(digest[:4], "big")
    torch.manual_seed(question_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(question_seed)
    return question_seed


def generate_dataset(
    config: ExperimentConfig,
    resume: bool = False,
    output_path: Path | None = None,
) -> Path:
    """Generate responses for semantic entropy analysis.

    Args:
        config: Experiment configuration
    """
    logger.info("=" * 80)
    logger.info("Starting Semantic Entropy Data Generation")
    logger.info("=" * 80)
    if type(config.data.num_questions) is not int or config.data.num_questions < 1:
        raise ValueError("num_questions must be a positive integer")
    if (
        type(config.generation.num_generations) is not int
        or config.generation.num_generations < 1
    ):
        raise ValueError("num_generations must be a positive integer")

    # Load dataset
    logger.info(f"Loading dataset: {config.data.dataset_name}")
    dataset_loader = load_dataset_by_name(
        config.data.dataset_name,
        seed=config.data.random_seed,
        nested_sample_prefix_size=config.data.nested_sample_prefix_size,
    )

    # Select few-shot examples
    logger.info(f"Selecting {config.data.num_few_shot} few-shot examples")
    few_shot_indices, few_shot_examples = dataset_loader.select_few_shot_examples(
        num_examples=config.data.num_few_shot
    )
    few_shot_ids = [str(example["id"]) for example in few_shot_examples]

    # Build few-shot prompt
    logger.info("Building few-shot prompt")
    prompt_builder = create_prompt_builder(brief_type='default')
    few_shot_prompt = prompt_builder.build_few_shot_prompt(few_shot_examples)

    logger.info("Few-shot prompt:")
    logger.info("-" * 80)
    logger.info(few_shot_prompt)
    logger.info("-" * 80)

    # Get validation questions
    logger.info(f"Loading {config.data.num_questions} validation questions")
    validation_examples = dataset_loader.get_validation_examples(
        num_examples=config.data.num_questions
    )
    if len(validation_examples) != config.data.num_questions:
        report_path = (
            output_path.with_name(f"{output_path.stem}_drop_report.json")
            if output_path is not None
            else Path(config.output_dir)
            / (
                f"{config.data.dataset_name}_n{config.data.num_questions}_"
                f"seed{config.data.random_seed}_drop_report.json"
            )
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "dataset": config.data.dataset_name,
                    "requested_question_count": config.data.num_questions,
                    "selected_question_count": len(validation_examples),
                    "missing_question_count": max(
                        0, config.data.num_questions - len(validation_examples)
                    ),
                    "unexpected_extra_question_count": max(
                        0, len(validation_examples) - config.data.num_questions
                    ),
                    "reason": "Dataset selection did not return the requested count.",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise ValueError(
            f"Dataset returned {len(validation_examples)} questions; requested "
            f"{config.data.num_questions}. See drop report: {report_path}"
        )
    question_ids = [str(example["id"]) for example in validation_examples]
    if not question_ids:
        raise ValueError("The selected dataset contains no validation questions")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Dataset question IDs must be unique")
    overlapping_ids = set(few_shot_ids).intersection(question_ids)
    if overlapping_ids:
        raise ValueError(
            "Few-shot questions overlap the evaluation set: "
            f"{sorted(overlapping_ids)}"
        )
    dataset_signature = hashlib.sha256(
        json.dumps(
            [
                {
                    "id": str(example["id"]),
                    "question": example["question"],
                    "context": example.get("context"),
                    "answers": example["answers"]["text"],
                }
                for example in validation_examples
            ],
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    model_name = config.model.model_name
    if (
        not model_name
        or model_name in {".", ".."}
        or Path(model_name).name != model_name
    ):
        raise ValueError("Model name must be a non-empty name, not a path")
    model_dir = config.model.resolved_model_dir()
    portable_config = config.to_dict()
    portable_config.pop("output_dir", None)
    portable_config["model"]["model_dir"] = None
    config_for_hash = dict(portable_config)
    config_for_hash["dataset_signature"] = dataset_signature
    config_for_hash["few_shot_question_ids"] = few_shot_ids
    config_hash = configuration_hash(config_for_hash)
    legacy_config_for_hash = config.to_dict()
    legacy_config_for_hash.pop("output_dir", None)
    legacy_config_for_hash["model"].pop("compute_dtype", None)
    legacy_config_for_hash["model"]["model_dir"] = str(model_dir.resolve())
    legacy_config_for_hash["dataset_signature"] = dataset_signature
    legacy_config_for_hash["few_shot_question_ids"] = few_shot_ids
    legacy_config_hash = configuration_hash(legacy_config_for_hash)
    using_legacy_output = False
    if output_path is None:
        output_path = (
            Path(config.output_dir)
            / model_name
            / config.data.dataset_name
            / str(len(validation_examples))
            / config_hash
            / "generations.json"
        )
        legacy_output_path = (
            Path(config.output_dir)
            / model_name
            / config.data.dataset_name
            / str(len(validation_examples))
            / legacy_config_hash
            / "generations.json"
        )
        if (
            resume
            and not output_path.with_name(
                output_path.name + ".checkpoint.json"
            ).exists()
            and legacy_output_path.with_name(
                legacy_output_path.name + ".checkpoint.json"
            ).is_file()
        ):
            output_path = legacy_output_path
            using_legacy_output = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    question_dir = output_path.parent / f"{output_path.stem}.questions"
    question_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_name(output_path.name + ".checkpoint.json")
    config_path = output_path.with_name(output_path.stem + "_config.json")
    run_metadata_path = output_path.with_name(output_path.stem + "_metadata.json")
    run_config = {
        "config": portable_config,
        "model_name": model_name,
        "model_revision": config.model.revision,
        "few_shot_prompt": few_shot_prompt,
        "few_shot_indices": few_shot_indices,
        "dataset_signature": dataset_signature,
    }
    if using_legacy_output:
        legacy_config = config.to_dict()
        legacy_config["model"].pop("compute_dtype", None)
        run_config = {
            "config": legacy_config,
            "model_name": model_name,
            "resolved_model_dir": str(model_dir),
            "few_shot_prompt": few_shot_prompt,
            "few_shot_indices": few_shot_indices,
            "dataset_signature": dataset_signature,
        }
    checkpoint = QuestionCheckpoint(
        checkpoint_path, question_ids, run_config, resume
    )
    if checkpoint.resuming_existing_state:
        with run_metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    else:
        metadata = {
            "timestamp": datetime.now().isoformat(),
            "config": config.to_dict(),
            "model_name": model_name,
            "model_dir": str(model_dir),
            "few_shot_indices": few_shot_indices,
            "few_shot_question_ids": few_shot_ids,
            "few_shot_prompt": few_shot_prompt,
            "num_questions": len(validation_examples),
            "question_ids": question_ids,
            "config_hash": config_hash,
            "generation_seed_policy": (
                "Per-question torch seed from the first 32 bits of "
                "SHA-256(random_seed:question_id)"
            ),
            "question_indexing": "seeded dataset sample order",
        }
        run_metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    pending = [
        idx for idx in range(len(validation_examples))
        if not checkpoint.is_completed(idx)
    ]
    generator = None
    manifest_path = output_path.parent / "run_manifest.json"
    if pending:
        logger.info("Loading model...")
        generator = CausalLMGenerator(config.model)
        metadata["model_loading"] = model_loading_metadata(generator.model)
        run_metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        write_run_manifest(
            manifest_path,
            config_for_hash,
            model_name,
            model_dir,
            getattr(getattr(generator, "model", None), "config", None),
            config.model.revision,
        )
        logger.info(f"GPU memory allocated: {generator.get_gpu_memory_mb():.1f} MiB")
    elif not manifest_path.is_file():
        write_run_manifest(
            manifest_path,
            config_for_hash,
            model_name,
            model_dir,
            configured_revision=config.model.revision,
        )

    logger.info("=" * 80)
    logger.info("Starting response generation")
    logger.info("=" * 80)
    total_answers = 0
    for idx, example in enumerate(tqdm(validation_examples, desc="Generating responses")):
        question_id = str(example["id"])
        question_path = question_dir / f"{idx:08d}.json"
        if checkpoint.is_completed(idx):
            with question_path.open("r", encoding="utf-8") as file:
                cached = json.load(file)
            high_temp = cached.get("high_temp_generations", {})
            responses = high_temp.get("responses", []) if isinstance(high_temp, dict) else []
            total_answers += len(responses)
            continue
        question = example['question']
        context = example.get('context')
        reference_answers = example['answers']['text']

        logger.info(f"\n[{idx+1}/{len(validation_examples)}] Question ID: {question_id}")
        logger.info(f"Question: {question}")
        logger.info(f"Reference answers: {reference_answers}")

        # Build complete prompt for this question
        complete_prompt = prompt_builder.build_query_prompt(
            few_shot_prompt, question, context or ""
        )

        if generator is None:
            raise RuntimeError("Generation model was not initialized")
        generation_seed = seed_question_generation(
            config.data.random_seed, question_id
        )
        generated = generator.generate_multiple(
            prompt=complete_prompt,
            gen_config=config.generation,
        )
        question_result: dict[str, Any] = {
            'question': question,
            'context': context,
            'reference_answers': reference_answers,
            'low_temp_generation': generated['low_temp'],
            'high_temp_generations': generated['high_temp'],
            'generation_seed': generation_seed,
        }
        temporary_question_path = question_path.with_name(
            question_path.name + ".tmp"
        )
        temporary_question_path.write_text(
            json.dumps(question_result, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_question_path.replace(question_path)
        checkpoint.mark_completed(idx)
        total_answers += len(generated["high_temp"]["responses"])

    metadata["num_answers"] = total_answers
    temporary_output = output_path.with_name(output_path.name + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as output_file:
        output_file.write(
            '{"metadata":'
            + json.dumps(metadata, ensure_ascii=False)
            + ',"generations":{'
        )
        for idx, question_id in enumerate(question_ids):
            if idx:
                output_file.write(",")
            output_file.write(json.dumps(question_id, ensure_ascii=False) + ":")
            with (question_dir / f"{idx:08d}.json").open(
                "r", encoding="utf-8"
            ) as file:
                output_file.write(file.read().strip())
        output_file.write("}}\n")
    temporary_output.replace(output_path)
    config.save(str(config_path))

    logger.info("=" * 80)
    logger.info("Generation complete!")
    logger.info(f"Total questions processed: {len(question_ids)}")
    logger.info(f"Total answers generated: {total_answers}")
    if generator is not None:
        logger.info(f"Final GPU memory: {generator.get_gpu_memory_mb():.1f} MiB")
    logger.info(f"Saved results to: {output_path}")
    logger.info(f"Configuration saved to: {config_path}")
    return output_path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate a resumable semantic entropy dataset"
    )

    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=str, help="Dataset to use")
    parser.add_argument(
        "--num_questions", "--num-questions", type=int,
        help="Number of questions to process"
    )
    parser.add_argument(
        "--num_few_shot", type=int,
        help="Number of few-shot examples"
    )
    parser.add_argument(
        "--num_generations", "--num-generations", type=int,
        help="Number of high-temperature generations per question"
    )
    parser.add_argument(
        "--temperature", "--temperature-high", type=float,
        help="Temperature for high-temperature sampling"
    )
    parser.add_argument("--temperature-low", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--do-sample",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sample responses (disable for greedy decoding)",
    )
    parser.add_argument("--seed", type=int, help="Question sampling seed")
    parser.add_argument("--output-dir", type=str, help="Results root directory")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    parser.add_argument("--model-dir", type=Path, help="Local model directory")
    parser.add_argument("--model-name", type=str, help="Model name for output naming")
    parser.add_argument("--resume", action="store_true", help="Resume a matching checkpoint")

    args = parser.parse_args()

    # Create configuration
    try:
        config = ExperimentConfig.load(str(args.config))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Could not load configuration {args.config}: {error}")

    # Override with command-line arguments
    if args.dataset is not None:
        config.data.dataset_name = args.dataset
    if args.num_questions is not None:
        config.data.num_questions = args.num_questions
    if args.num_few_shot is not None:
        config.data.num_few_shot = args.num_few_shot
    if args.seed is not None:
        config.data.random_seed = args.seed
    if args.num_generations is not None:
        config.generation.num_generations = args.num_generations
    if args.temperature is not None:
        config.generation.temperature_high = args.temperature
    if args.temperature_low is not None:
        config.generation.temperature_low = args.temperature_low
    if args.top_p is not None:
        config.generation.top_p = args.top_p
    if args.top_k is not None:
        config.generation.top_k = args.top_k
    if args.max_new_tokens is not None:
        config.generation.max_new_tokens = args.max_new_tokens
    if args.do_sample is not None:
        config.generation.do_sample = args.do_sample
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if config.data.num_questions <= 0 or config.generation.num_generations <= 0:
        parser.error("--num_questions and --num_generations must be positive")
    if args.model_dir is not None:
        config.model.model_dir = str(args.model_dir)
    if args.model_name is not None:
        config.model.model_name = args.model_name
    elif args.model_dir is not None:
        config.model.model_name = args.model_dir.name
    else:
        config.model.model_name = config.model.resolved_model_dir().name

    # Run generation
    generate_dataset(config, resume=args.resume, output_path=args.output)


if __name__ == "__main__":
    main()
