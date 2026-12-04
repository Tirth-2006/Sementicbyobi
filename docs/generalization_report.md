# Pipeline Generalization: Evidence and Live-Run Status

## Summary

The frozen README regression passes. A real Qwen3-1.7B, N=7 run completed
generation, NLI semantic entropy, correctness, teacher-forced scoring, token
entropy, and hidden-state extraction. A real generation process was interrupted
after three question checkpoints, resumed, and matched the uninterrupted run
across generation, correctness, semantic entropy, teacher-forced scores, token
entropy, and hidden-state arrays.

The sampler audit found and fixed a large-N nesting loophole: `random.sample`
could switch strategies and change the first 100 IDs for N=5000. The configured
legacy prefix now preserves the exact original N=100 sample while extending it
deterministically. Against the cached TriviaQA dataset, N=100 matched the
original Qwen IDs and was a prefix of N=250 and N=5000.

The real N=7 hidden-state predictive evaluation correctly refused to fit:
there were only 3 incorrect questions, below the legacy preset's four-per-class
minimum. New configurations now use repeated 5-fold CV and require at least 25
examples per label at the input precheck. Re-running the N=7 evaluator with the
new default produced the clear error `Nested cross-validation requires at least
25 questions per label`. An N=250 live generation was started during validation
but stopped at 65/250 when the user clarified that a real N=250 run was not
requested; the partial checkpoint is preserved at
`results/Qwen3-1.7B/trivia_qa/250/53027e893b351e9a/`. No N=250 downstream
evaluation or first-100 comparison was run. The goal is reproducible execution
for the user's planned N=1000 cloud run, not completing this local N=250 run.

## Requested source and test checks

| # | Check | Status | Source evidence | Test evidence |
|---|---|---|---|---|
| 1 | NaN/Inf guards for logits, entropy, hidden states | PASS | `src/uncertainty/token_uncertainty/predictive_entropy.py:111-121`; `src/uncertainty/token_uncertainty/teacher_forcing.py:72-107`; `src/uncertainty/hidden_states/extraction.py:106-107` | `test_score_entropy_rejects_non_finite_logits` (`tests/test_token_uncertainty.py:107`); `test_hidden_state_extraction_rejects_non_finite_model_states` (`tests/test_generalized_scripts.py:432`); `test_require_finite` (`tests/test_hidden_states.py:36`) |
| 2 | Per-fold class-count guard | PASS | `src/uncertainty/evaluation/predictive_probes.py:77-110`; `scripts/evaluation/evaluate_hidden_state_predictive.py:180-184` | `test_nested_oof_rejects_too_few_examples_for_stratified_folds` (`tests/test_predictive_probes.py:51`). Live N=7 evaluation failed clearly as intended: 3 incorrect examples, minimum 4 per label. |
| 3 | Generation and hidden-state checkpoint/resume | PASS | `scripts/data/generate_data.py:200-308`; `scripts/hidden_states/extract_hidden_state_features.py:246-414`; `src/uncertainty/hidden_states/checkpoint.py` | `test_generation_resumes_after_a_partial_run` (`tests/test_generalized_scripts.py:454`); `test_extractors_checkpoint_each_question_and_resume` (`tests/test_post_token_dispersion_predictive.py:209`). Live generation was killed after indices 0-2 and resumed; hidden extraction has test-backed resume but was not itself killed live. |
| 4 | NLI entailment index read from `id2label` | PASS | `src/uncertainty/semantic/clustering.py:37-63` | `test_entailment_label_index_comes_from_model_mapping` (`tests/test_semantic.py:66`). Live model mapping: contradiction=0, entailment=1, neutral=2. |
| 5 | Output namespaced by model/dataset/N/config hash | PASS | `scripts/data/generate_data.py:178-189` | `test_generation_checkpoints_and_streams_variable_question_counts` (`tests/test_generalized_scripts.py:149`). Live paths include model, dataset, N, and hash. |
| 6 | Manifest has config, pinned HF revision, library versions, Git commit | FAIL (revision unavailable) | `src/uncertainty/utils/run_manifest.py:48-85` | The manifest records configuration, package versions, and Git commit. The live local model has `pinned_hf_revision: null`; the local directory identity is not an HF revision. |
| 7 | Experiment seeds are configuration-backed | PASS | `configs/default.yaml:20,26-28` | `test_pipeline_sources_do_not_reintroduce_model_or_shape_coupling` (`tests/test_generalization_guard.py:26`) guards against buried historical seeds in `src/` and `scripts/`. |
| 8 | Few-shot IDs excluded from evaluation IDs | PASS | `scripts/data/generate_data.py:140-145` | `test_generation_rejects_few_shot_overlap_with_evaluation_ids` (`tests/test_generalized_scripts.py:99`); the generated artifact also records both ID lists. |
| 9 | N=100 is a stable nested prefix of larger samples and matches the original IDs | PASS | `src/uncertainty/config.py:114-125`; `src/uncertainty/data/data_loader.py:99-122`; `configs/default.yaml:21` | `test_triviaqa_validation_samples_are_prefix_nested_for_fixed_seed` (`tests/test_generalized_scripts.py:60`) checks N=100, 250, 1000, and 5000. A live sampler check matched the frozen original N=100 IDs and confirmed the prefix at N=250 and N=5000. |
| 10 | Unsupported dataset name fails clearly | PASS | `src/uncertainty/data/data_loader.py:171` | `test_unsupported_dataset_name_fails_with_clear_error` (`tests/test_generalized_scripts.py:88`). TriviaQA validation is the only implemented dataset/split. |
| 11 | Keep legacy 2-fold Qwen-100 preset and use repeated 5-fold for new configs | PASS | `configs/default.yaml:29-31` and `src/uncertainty/evaluation/predictive_probes.py:25-28` define the generic 5×5, 5-repeat default; `configs/experiments/qwen3_triviaqa.yaml:27-30` preserves the legacy 2×2, 1-repeat protocol; `configs/experiments/hidden_state_probes.yaml:32-34` uses the new preset. | `test_experiment_presets_load_with_intended_cv` (`tests/test_config.py:84`) loads both complete presets and checks their fold counts; `test_nested_oof_shapes_and_range` (`tests/test_predictive_probes.py:19`) checks 25 outer-fold results for the default. |

### Static literal/model scan

The requested literal search returned matches across 56 source, script, config,
and test files. Most are config defaults, tests, small algorithmic constants,
or generic shape/count calculations. No fixed `(100, 29, 4, 2048)` feature
shape, fixed hidden-state index 28, Qwen-specific model path, or numeric EOS ID
remains in runnable pipeline code or the experiment presets. The hidden-state
probe preset's `index: -1` is loaded by
`scripts/hidden_states/evaluate_post_token_hidden_state_dispersion.py:83-89`,
then resolved against the model's returned state count. The mock extraction
test confirms the configured index reaches the extractor:
`test_extractors_checkpoint_each_question_and_resume`
(`tests/test_post_token_dispersion_predictive.py:210`). The generator's public
method signature still has defaults matching the YAML generation settings; the
standard pipeline passes the YAML-backed `GenerationConfig`. The CI guard is
targeted at known model/shape/seed/question-count coupling rather than banning
every occurrence of these numbers.

## Live Qwen3-1.7B, N=7

Run directory: `results/Qwen3-1.7B/trivia_qa/7/23822db8c8463914/`.

- Generation: 7 questions, 70 high-temperature answers; 4 correct / 3 incorrect.
- Real NLI: DeBERTa-v3-small; label index 1; entailment threshold 0.5.
- Semantic entropy AUROC: 1.0 on this small sample.
- Token entropy: 70 answers, zero scoring failures, 189 independent formula checks; AUROC for incorrect answers 0.9167 and AURAC 0.85748.
- Boundary audit: 26/70 answers contain a boundary-crossing token.
- Hidden states: 28 transformer layers, hidden dimension 2048, 29 returned states; arrays are finite. The live evaluator used the legacy 2×2 preset and rejected the 4/3 class split because each class needs at least four examples. The generic repeated-5-fold preset's precheck requires at least 25 examples per label.
- Manifest: Python 3.13.0; PyTorch 2.15.0+cu132; Transformers 4.57.6; Accelerate 1.16.0; bitsandbytes 0.50.2; datasets 4.4.1; Git HEAD `857217219c5477bad782ba10454697d656872f6b`; HF revision is null for the local model.

### Three-question manual diagnostics

`manual_checks/check_local_model.py` was run on three saved questions with the
configured generation parameters.

| Diagnostic | Result |
|---|---|
| Architecture | 28 layers, hidden dimension 2048, 29 hidden-state outputs |
| Tokenizer | `Qwen2TokenizerFast`; default call does not add BOS; fast tokenizer; pad token `<|endoftext|>`; right padding |
| Boundary crossing | 6/89 answer tokens (6.74%) across the 3 questions |
| Max-token share | 33/33 raw generations (100%) reached `max_new_tokens=64` |
| Stop behavior | Post-generation stop-sequence cleanup passed all 33 cases; a stop string appeared in all 33 raw outputs. This is truncation after generation, not early termination. |
| Finite values | fp16 and bf16 logits and hidden states were finite on all three prompts |
| NLI mapping | `{0: contradiction, 1: entailment, 2: neutral}`; threshold 0.5 |
| Pinned HF revision | None; weights are loaded from a local directory |
| Generation time | 64.29s, 66.69s, 89.53s per question; mean 73.50s |
| Peak GPU memory | 1346.2 MiB allocated; 2936.0 MiB reserved on a 4096 MiB RTX 2050 |
| Hidden-state storage | 5.44 MiB per question for answer/question arrays; projected 1.33 GiB for N=250 |

The stop-cleaning behavior matches the current implementation, so it was not
changed. If early termination at the first stop sequence is required, that is a
method/runtime decision because all diagnostic generations reached the token
cap before post-generation truncation.

## Interruption/resume comparison

The live N=7 generation was stopped after three completed question checkpoints
and restarted with `--resume`. It completed the remaining four questions and
skipped the saved questions. The resumed question records were identical to the
uninterrupted records. Recomputed correctness, semantic-entropy question
results, teacher-forced question scores, token-entropy answers, and both
hidden-state arrays were also identical.

## Frozen regression and validation

`test_frozen_qwen_pipeline_matches_readme_metrics`
(`tests/test_frozen_readme_metrics.py:15-70`) passed against the external frozen
artifacts: 100 questions, 27 correct / 73 incorrect, semantic AUROC 0.8415,
and token entropy AUROC 0.8519.

The frozen README regression passed again after the CV-preset changes:
**1 passed**, confirming 100 questions, 27 correct / 73 incorrect, semantic
AUROC 0.8415, and token AUROC 0.8519. The focused config/CV/predictive tests
passed: **27 passed**. After wiring the hidden-state index from config, the full
suite passed: **167 passed** with the frozen baseline configured.
`compileall` and `git diff --check` passed.

## Remaining decisions and live work

1. **N=250 validation:** intentionally stopped at 65/250 after scope
   clarification. Its partial output is not treated as a completed validation
   result; no first-100 comparison was run.
2. **HF revision:** provide a pinned Hub revision for these weights, or decide
   that local-model provenance should instead use a local immutable model
   checksum/commit. The current manifest correctly does not mislabel a local
   repository commit as an HF revision.
3. **Early stopping:** decide whether stop sequences should terminate model
   generation rather than only truncate decoded output afterward.
