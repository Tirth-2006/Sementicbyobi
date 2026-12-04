"""Run live model diagnostics against a saved generation artifact.

Requires a supported local causal LM in ``UNCERTAINTY_MODEL_DIR`` and the
generation artifact to inspect. Example:
``python manual_checks/check_local_model.py --generation-file results/.../generations.json``
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoConfig

from uncertainty.config import get_default_config, resolve_model_dir
from uncertainty.data.prompt_builder import create_prompt_builder
from uncertainty.generation.generator import CausalLMGenerator, STOP_SEQUENCES
from uncertainty.generation.sampling import resolve_sampling_kwargs
from uncertainty.hidden_states.extraction import build_prompt


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def check_generation_artifact(
    generation_file: Path,
    question_limit: int,
    target_questions: int,
) -> None:
    artifact = load_json(generation_file)
    generations = artifact.get("generations")
    if not isinstance(generations, dict) or len(generations) < question_limit:
        raise ValueError(
            f"{generation_file} must contain at least {question_limit} questions"
        )
    run_metadata = load_json(
        generation_file.with_name("generations_metadata.json")
    )
    metadata = artifact.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Generation artifact has no metadata object")
    few_shot_prompt = run_metadata.get("few_shot_prompt")
    if not isinstance(few_shot_prompt, str):
        raise ValueError("Generation metadata has no saved few-shot prompt")
    selected = list(generations.items())[:question_limit]
    model_name = run_metadata.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Generation metadata has no model name")

    config = get_default_config()
    config.model.model_name = model_name
    config.model.model_dir = str(resolve_model_dir())
    config_file = generation_file.with_name("generations_config.json")
    saved_config = load_json(config_file)
    saved_model = saved_config.get("model", {})
    saved_generation = saved_config.get("generation", {})
    if not isinstance(saved_model, dict) or not isinstance(saved_generation, dict):
        raise ValueError("Saved generation configuration is malformed")
    config.model.revision = saved_model.get("revision")
    for key, value in saved_generation.items():
        if not hasattr(config.generation, key):
            raise ValueError(f"Unknown saved generation setting: {key}")
        setattr(config.generation, key, value)

    generator = CausalLMGenerator(config.model)
    model = generator.model
    tokenizer = generator.tokenizer
    model_config = model.config
    num_layers = getattr(model_config, "num_hidden_layers", None)
    hidden_size = getattr(model_config, "hidden_size", None)
    if type(num_layers) is not int or type(hidden_size) is not int:
        raise ValueError("Model config must expose num_hidden_layers and hidden_size")
    bos_token_id = tokenizer.bos_token_id
    probe_ids = tokenizer(
        "BOS diagnostic", add_special_tokens=True
    )["input_ids"]
    adds_bos = (
        bos_token_id is not None
        and bool(probe_ids)
        and probe_ids[0] == bos_token_id
    )
    print(f"num_hidden_layers: {num_layers}")
    print(f"hidden_dim: {hidden_size}")
    print(
        "tokenizer: "
        f"add_bos_token_setting={getattr(tokenizer, 'add_bos_token', None)}, "
        f"default_call_adds_bos={adds_bos}, "
        f"is_fast={tokenizer.is_fast}, pad_token={tokenizer.pad_token!r}, "
        f"padding_side={tokenizer.padding_side}"
    )

    prompt_builder = create_prompt_builder(brief_type="default")
    prompts: list[str] = []
    boundary_tokens = 0
    answer_tokens = 0
    for _, record in selected:
        if not isinstance(record, dict):
            raise ValueError("Generation question record must be an object")
        prompt = prompt_builder.build_query_prompt(
            few_shot_prompt,
            record["question"],
            record.get("context") or "",
        )
        prompts.append(prompt)
        responses = record["high_temp_generations"]["responses"]
        for response in responses:
            answer = response["response"]
            encoded = tokenizer(
                prompt + answer,
                add_special_tokens=True,
                return_offsets_mapping=True,
            )
            offsets = encoded["offset_mapping"]
            for start, end in offsets:
                if end > start and start < len(prompt) + len(answer) and end > len(prompt):
                    answer_tokens += 1
                    if start < len(prompt) < end:
                        boundary_tokens += 1
    if answer_tokens == 0:
        raise ValueError("No answer tokens were aligned for boundary diagnostics")
    print(
        "boundary_crossing_token_rate: "
        f"{boundary_tokens}/{answer_tokens} "
        f"({boundary_tokens / answer_tokens:.2%}) "
        f"over {question_limit} questions"
    )

    input_device = model.get_input_embeddings().weight.device
    hidden_state_count: int | None = None
    precision_results: dict[str, list[bool]] = {"fp16": [], "bf16": []}
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt").to(input_device)
        for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=dtype
            ):
                output = model(
                    **encoded,
                    output_hidden_states=True,
                    use_cache=False,
                )
            states = output.hidden_states
            if not isinstance(states, tuple) or not states:
                raise ValueError("Model did not return hidden states")
            if hidden_state_count is None:
                hidden_state_count = len(states)
            precision_results[name].append(
                bool(torch.isfinite(output.logits).all())
                and all(bool(torch.isfinite(state).all()) for state in states)
            )
            del output, states
    if hidden_state_count != num_layers + 1:
        raise ValueError(
            f"Returned {hidden_state_count} hidden states for {num_layers} layers"
        )
    print(f"hidden_state_count: {hidden_state_count} (layers + 1: PASS)")
    for name, results in precision_results.items():
        print(f"{name}_finite_logits_and_hidden_states: {all(results)}")

    torch.cuda.reset_peak_memory_stats()
    generation_times: list[float] = []
    token_counts: list[int] = []
    stop_checks: list[bool] = []
    observed_stops = 0
    for prompt in prompts:
        question_start = time.perf_counter()
        for temperature, count in (
            (config.generation.temperature_low, 1),
            (config.generation.temperature_high, config.generation.num_generations),
        ):
            encoded = tokenizer(prompt, return_tensors="pt").to(input_device)
            prompt_length = encoded["input_ids"].shape[1]
            sampling = resolve_sampling_kwargs(
                temperature,
                config.generation.top_p,
                config.generation.top_k,
                config.generation.do_sample,
            )
            for _ in range(count):
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=config.generation.max_new_tokens,
                        **sampling,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                answer_ids = generated[0, prompt_length:]
                raw_answer = tokenizer.decode(
                    answer_ids, skip_special_tokens=True
                )
                cleaned_answer = generator._clean_answer(raw_answer)
                matched_stop = next(
                    (sequence for sequence in STOP_SEQUENCES if sequence in raw_answer),
                    None,
                )
                expected_answer = (
                    raw_answer.split(matched_stop, maxsplit=1)[0].strip()
                    if matched_stop is not None
                    else raw_answer.strip()
                )
                stop_checks.append(cleaned_answer == expected_answer)
                observed_stops += matched_stop is not None
                token_counts.append(int(answer_ids.numel()))
        generation_times.append(time.perf_counter() - question_start)

    if generator._clean_answer("answer\nQuestion: next") != "answer":
        raise ValueError("Generation stop-rule cleaning check failed")
    max_token_share = sum(
        count >= config.generation.max_new_tokens for count in token_counts
    ) / len(token_counts)
    print(
        "max_new_tokens_hit_share: "
        f"{sum(count >= config.generation.max_new_tokens for count in token_counts)}"
        f"/{len(token_counts)} ({max_token_share:.2%})"
    )
    print(
        "stop_rule: "
        f"{all(stop_checks)} (cleaning check PASS; "
        f"observed stop sequences {observed_stops}/{len(stop_checks)})"
    )
    print(
        "generation_seconds_per_question: "
        + ", ".join(f"{elapsed:.2f}" for elapsed in generation_times)
    )
    print(
        "generation_seconds_per_question_mean: "
        f"{sum(generation_times) / len(generation_times):.2f}"
    )
    print(
        "peak_gpu_memory_mib: "
        f"allocated={torch.cuda.max_memory_allocated() / 1024**2:.1f}, "
        f"reserved={torch.cuda.max_memory_reserved() / 1024**2:.1f}"
    )

    manifest = load_json(generation_file.parent / "run_manifest.json")
    pinned_revision = manifest.get("model", {}).get("pinned_hf_revision")
    print(f"pinned_hf_revision: {pinned_revision!r}")

    from transformers import AutoConfig

    nli_name = load_json(generation_file.parent / "semantic_entropy.json")[
        "metadata"
    ]["model"]
    semantic_metadata = load_json(
        generation_file.parent / "semantic_entropy.json"
    )["metadata"]
    nli_config = AutoConfig.from_pretrained(nli_name, local_files_only=True)
    label_mapping = nli_config.id2label
    label_index = semantic_metadata["entailment_label_index"]
    if str(label_index) not in label_mapping and label_index not in label_mapping:
        raise ValueError(f"NLI entailment index {label_index} is absent from id2label")
    label = label_mapping.get(label_index, label_mapping.get(str(label_index)))
    if not isinstance(label, str) or "entail" not in label.lower():
        raise ValueError(f"NLI index {label_index} does not identify entailment")
    print(
        f"nli_label_mapping: {label_mapping}; entailment_index={label_index}; "
        f"threshold={semantic_metadata['entailment_threshold']}"
    )

    hidden_dir = (
        generation_file.parent
        / "hidden_states"
        / model_name
        / "predictor"
    )
    hidden_metadata = load_json(hidden_dir / "metadata.json")
    num_questions = hidden_metadata["num_questions"]
    arrays = (
        hidden_dir / "answer_features.npy",
        hidden_dir / "question_features.npy",
    )
    total_bytes = sum(path.stat().st_size for path in arrays)
    per_question = total_bytes / num_questions
    print(
        "hidden_state_array_storage_per_question: "
        f"{per_question / 1024**2:.2f} MiB"
    )
    print(
        f"hidden_state_array_storage_projected_n{target_questions}: "
        f"{per_question * target_questions / 1024**3:.2f} GiB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-file", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=3)
    parser.add_argument("--target-questions", type=int, default=250)
    args = parser.parse_args()
    if args.questions < 1 or args.target_questions < 1:
        parser.error("--questions and --target-questions must be positive")
    check_generation_artifact(
        args.generation_file,
        args.questions,
        args.target_questions,
    )


if __name__ == "__main__":
    main()
