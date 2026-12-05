# Reproducibility guide

What can be run from a clean clone, what needs external artifacts, and how to record the
details that were not captured originally.

## 1. Offline checks (any machine, no GPU, no downloads)

```bash
python -m pip install -r requirements-test.txt
python -m pip install -e .
python -m pytest
```

CI runs exactly this (plus a CPU build of PyTorch so the torch-specific tests run) and also builds a
wheel, installs it in a clean environment and imports the package from outside the repository.

## 2. Model-backed stages

Require an editable project install, a CUDA-capable PyTorch, `requirements.txt`, and a local
model directory:

```bash
python -m pip install -e .
export UNCERTAINTY_MODEL_DIR=/path/to/local-causal-lm
```

For a long-running extraction, use `requirements-lock.txt` and the Python/CUDA build recorded in
that lock's header. The lock pins the package environment; extraction metadata records Python,
platform, and package versions, and the checkpoint fingerprint rejects a resume under a different
environment.

```powershell
python -m pip install -r requirements-lock.txt
```

All model-loading scripts go through `uncertainty.models`, which raises a clear error when the
variable is unset or the directory lacks `config.json`. Pass `--model-dir` to select a different
local model without changing the environment variable. Configure `model.quantization` as
`none`, `8bit`, `4bit`, or `4bit_nf4_double`, and `model.compute_dtype` as `float16`,
`bfloat16`, or `float32`. For example, an unquantized cloud run can use:

```yaml
model:
  name: model-a
  quantization: none
  compute_dtype: bfloat16
  device_map: auto
```

Save that configuration and pass it with `--config` to `scripts.data.generate_data`.
Use `float16` if the rented GPU does not support BF16. Generation metadata records the effective
loader settings, and answer-scoring/hidden-state stages inherit those settings from the generation
artifact. Quantized modes require bitsandbytes; `none` does not.

The hidden-state extractors accept arbitrary question counts and local model directories. Each
model writes to a separate directory, and answer/question tensors are `.npy` memory maps rather
than compressed archives:

```powershell
python -m scripts.hidden_states.extract_hidden_state_features `
  --generation-file data\generated\my_run.json `
  --correctness-file data\generated\my_run_low_temp_correctness.json `
  --model-dir D:\models\model-a `
  --model-name model-a `
  --output-dir data\generated\hidden_states

python -m scripts.hidden_states.evaluate_post_token_hidden_state_dispersion `
  --generation-file data\generated\my_run.json `
  --correctness-file data\generated\my_run_low_temp_correctness.json `
  --model-dir D:\models\model-a `
  --model-name model-a `
  --output-dir data\generated\hidden_states
```

If extraction is interrupted, rerun the same command with `--resume`. A checkpoint records the
sorted question-ID order and run settings; mismatched inputs or model settings are rejected. Use a
different `--model-name` for each model to keep outputs and checkpoints separate. The post-token
extractor defaults to the model's final returned hidden state; `--hidden-state-index` selects an
absolute returned-state index. For model-size-independent comparisons, use
`--hidden-state-depth 50%`, `--hidden-state-depth 75%`, or `--hidden-state-depth last`; each depth
is written to a separate output directory. Relative depths map to the nearest layer index, with
index 0 reserved for the embedding output. Final normalization behavior remains architecture and
Transformers-version specific.
The predictive evaluator accepts the resulting `.npy` files and can be pointed at model-specific
artifacts:

```powershell
python -m scripts.hidden_states.evaluate_post_token_dispersion_predictive `
  --hidden-features data\generated\hidden_states\model-a\predictor\question_features.npy `
  --hidden-metadata data\generated\hidden_states\model-a\predictor\metadata.json `
  --post-token-features data\generated\hidden_states\model-a\post_token\answer_features.npy `
  --output-prefix model-a_post_token_dispersion
```

Evaluation scripts no longer default to the frozen model's artifacts. Supply each required
artifact path explicitly; related correctness, boundary-audit, and output paths are derived from
the primary input filename where that relationship is unambiguous. The predictor-state probe
requires explicit hidden features, metadata, correctness, token-entropy, and semantic-entropy
paths:

```powershell
python -m scripts.evaluation.evaluate_hidden_state_predictive `
  --hidden-features data\generated\hidden_states\model-a\predictor\question_features.npy `
  --hidden-metadata data\generated\hidden_states\model-a\predictor\metadata.json `
  --correctness-file data\generated\model-a\correctness.json `
  --token-entropy-file data\generated\model-a\token_entropy_question.csv `
  --semantic-entropy-file data\generated\model-a\clusters.json `
  --output-prefix model-a_hidden_state_probe
```

### Generate and score an arbitrary number of questions

The shared `configs/default.yaml` holds generation, semantic, and evaluation parameters.
CLI options override the file for a run. The question count and high-temperature answer count
are configuration values, not data-shape requirements. By default, generated output is namespaced under
`results/{model}/{dataset}/{N}/{config_hash}/generations.json`, with a `run_manifest.json`
recording the effective configuration, known Hugging Face revision, library versions, and Git
commit. Generated output is sorted by question ID, checkpointed after each question, and
assembled from disk-backed question files. Re-run a failed generation with the same arguments and
`--resume`; the checkpoint rejects a changed model, dataset, prompt, or generation configuration.
The generated path and model name keep parallel model runs separate. Use the printed path as the
input to the next stage; `--output` is an explicit path override:

```powershell
python -m scripts.data.generate_data `
  --dataset trivia_qa `
  --num_questions 240 `
  --num_generations 12 `
  --model-dir D:\models\model-a `
  --model-name model-a `
  --output data\generated\model-a\run.json

python -m scripts.data.generate_data `
  --dataset trivia_qa `
  --num_questions 240 `
  --num_generations 12 `
  --model-dir D:\models\model-a `
  --model-name model-a `
  --output data\generated\model-a\run.json `
  --resume

python -m scripts.evaluation.evaluate_low_temp_correctness `
  --input data\generated\model-a\run.json `
  --output data\generated\model-a\correctness.json

python -m scripts.semantic.evaluate_semantic_entropy `
  --input data\generated\model-a\run.json `
  --output data\generated\model-a\clusters.json `
  --nli-model microsoft/deberta-large-mnli

python -m scripts.analysis.audit_token_boundaries `
  --input data\generated\model-a\run.json `
  --model-dir D:\models\model-a `
  --output data\generated\model-a\boundary_audit.json

python -m scripts.token_entropy.score_teacher_forced `
  --input data\generated\model-a\run.json `
  --clusters data\generated\model-a\clusters.json `
  --model-dir D:\models\model-a `
  --model-name model-a `
  --output-dir data\generated

python -m scripts.token_entropy.calculate_token_entropy `
  --input data\generated\model-a\run.json `
  --scores data\generated\model-a\teacher_forced_scores.json `
  --correctness data\generated\model-a\correctness.json `
  --boundary-audit data\generated\model-a\boundary_audit.json `
  --model-dir D:\models\model-a `
  --output-json data\generated\model-a\token_entropy.json `
  --output-csv data\generated\model-a\token_entropy_question.csv `
  --output-report data\generated\model-a\token_entropy_report.md
```

The teacher-forcing and token-entropy scorers also checkpoint per question and write their final
JSON incrementally. Add `--resume` to continue an interrupted run. The generation, semantic,
teacher-forcing, token-entropy, and hidden-state stages accept explicit artifact paths and derive
question/answer counts from those artifacts; contiguous zero-based answer indices remain a data
integrity invariant. The dataset loader currently implements TriviaQA; question and answer counts
can be changed independently within that dataset.

The generic default uses repeated stratified 5-fold outer and inner CV with five outer repeats.
For the historical Qwen3-1.7B, 100-question evaluation, pass
`--config configs/experiments/qwen3_triviaqa.yaml` to retain its legacy 2-fold, 1-repeat
protocol. `configs/experiments/hidden_state_probes.yaml` is a complete repeated-5-fold preset;
its `hidden_states.index: -1` selects the final returned hidden state without assuming a model
layer count.

## 3. Frozen artifacts (not committed)

The reported analysis reads these files from `data/generated/` (prefix
`trivia_qa_qwen3_20261024_162539`):

| Artifact | Produced by | Notes |
|---|---|---|
| `<prefix>.json` | `scripts/data/generate_data.py` | N questions × configured low/high-temperature answers; settings are stored in metadata |
| `<prefix>_clusters.json` | `scripts/semantic/evaluate_semantic_entropy.py` | NLI clusters and entropy |
| `<prefix>_low_temp_correctness.json` | `scripts/evaluation/evaluate_low_temp_correctness.py` | binary target |
| `<prefix>_teacher_forced_scores.json` | `scripts/token_entropy/score_teacher_forced.py` | |
| `<prefix>_token_entropy*.{json,csv}` | `scripts/token_entropy/calculate_token_entropy.py` | |
| `<prefix>_hidden_state*.npy` | `scripts/hidden_states/extract_hidden_state_features.py` | Historical artifacts may be float16; new extractions use disk-backed float32 maps |

Large JSON/NPZ/model files are intentionally kept out of default Git history. If you publish them
(e.g. a GitHub Release or Hugging Face dataset), record their SHA-256 here.
Small curated reports are tracked under [`results/`](../results/README.md).

## 4. Model provenance

SHA-256 hashes of the historical local checkpoint and tokenizer files, plus Python and package
versions, were recorded on 8 November 2026 in
[`results/provenance/model_provenance.json`](../results/provenance/model_provenance.json).

Limits of this record: the upstream Hugging Face commit revision was **not** captured when the
experiments ran (`hf_snapshot_revision` is `null`), the hashes assume the files on disk were not
modified after the experiments, and the package versions describe the environment on the recording
date. To regenerate it for another copy of the model:

```bash
export UNCERTAINTY_MODEL_DIR=/path/to/local-model
python scripts/utils/record_model_provenance.py
```

By default this writes a model-named provenance file under `results/provenance/`; pass `--output`
to choose another destination. The record includes model/config/tokenizer/weight hashes and
package versions, but no absolute model path.

## 5. Environments

| Purpose | File |
|---|---|
| Offline tests / CI | `requirements-test.txt` (CPU, numpy ≥ 2.0) |
| Full model experiments | `requirements.txt` (adds torch, transformers, bitsandbytes, …) |
| Package metadata | `pyproject.toml` (`pip install -e .[models]` for model extras) |

`requirements*.txt` use lower bounds. For an exact record of a working environment, the provenance
script stores installed versions of the key packages.

## 6. End-to-end commands

Run order (each needs the previous stage's artifact): E1 → E2 → E3a → E4 → E5 → E6/E7 → E8 → E9 → E10,
see the [experiment index](experiments/experiment_index.md). Full one-command reproduction is **not**
claimed, because the generated corpus and tensors are not committed and have not been re-run from
scratch in a clean environment.
