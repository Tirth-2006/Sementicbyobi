# Pipeline Generalization Audit

## Summary

The generation and post-generation pipeline now takes its experiment settings
from `configs/default.yaml` with CLI overrides, derives hidden-state dimensions
from the loaded model, checkpoints work by question, and keeps default
generation outputs isolated by model, dataset, question count, and configuration
hash. The historical prompts, sampling parameters, entailment/classification
thresholds, and evaluation protocol were preserved.

## Static checks

- Searched `src/`, `scripts/`, `configs/`, and `tests/` for the requested
  question counts, model names/paths, seeds, shape dimensions, fold counts, NLI
  settings, and dataset identifiers.
- No runnable source or script contains a Qwen-specific model path/name, a
  numeric EOS token ID, a fixed layer-28 access, the old fixed feature shape,
  the old experiment seeds, or a CLI default that forces 100 questions.
  `UNCERTAINTY_MODEL_DIR` remains as an intentional environment-variable name,
  not as a machine-specific model path. Qwen references remain in the frozen
  regression fixture only.
- Experiment defaults, including generation sampling values, dataset count,
  NLI threshold/model, evaluation seeds, folds, and statistical resample
  counts, are present in `configs/default.yaml`. Other numeric literals found
  in code are used for algorithmic operations, validation, or memory chunking;
  they do not impose a fixed question count or model shape.
- Model output dimensions and the final hidden-state index are determined from
  the loaded model configuration and returned hidden-state tuple.
- Entailment class mapping is obtained from the NLI model's `id2label`; the NLI
  model and entailment threshold are configurable.
- TriviaQA sampling uses a seeded RNG, stores selected evaluation question IDs
  in output metadata, and stores few-shot IDs separately. Few-shot examples
  come from training data and are checked against selected evaluation IDs.
  A short dataset now generates a drop report and fails rather than silently
  reducing the requested question count.
- Default generation outputs use
  `results/{model}/{dataset}/{n}/{config_hash}/`. The hash incorporates the
  resolved model directory and dataset signature, preventing different models
  or selected datasets from sharing the default run directory.
- Run manifests record the configuration, available Hugging Face revision,
  package environment, and Git commit. A revision can be absent for arbitrary
  local model directories when no revision is supplied or discoverable.
- A source guard test rejects the previously identified model, token-ID,
  shape/layer, seed, and fixed-question-count couplings from `src/` and
  `scripts/`.

## Dynamic checks

| Check | Result |
|---|---|
| Frozen 100-question post-generation regression | Passed: 100 questions, 27 correct / 73 incorrect, semantic AUROC 0.8415, token AUROC 0.8519 |
| Variable-N generation and downstream AUROC helpers | Tests passed for N=7 and N=250 |
| Different fake-model hidden dimensions/layer count | Passed; feature shape follows the fake model config |
| First answer-token alignment with and without BOS | Passed; predictor position remains `p-1` |
| Three-positive/97-negative fold imbalance | Rejected with a clear insufficient-class-count error |
| Non-finite hidden states, logits, NLI scores, and probe outputs | Rejected by validation guards |
| Partial generation/extraction restart | Checkpoint/resume tests passed |
| Repeat-run determinism | Test passed for the same configuration |
| Full test suite | 161 passed |
| Python compilation and `git diff --check` | Passed |
| CLI help for generation, semantic evaluation, hidden-state evaluation, and extraction | Passed with the source package on `PYTHONPATH` |

The frozen regression consumes the existing external Qwen artifacts. Its test
skips when those artifacts are not provisioned and no
`UNCERTAINTY_BASELINE_DIR` is set; setting that variable to a missing or
incomplete directory fails the regression rather than substituting data. The
test lowers only bootstrap/simulation counts to keep the regression quick; it
asserts the historical point metrics and class counts.

Variable-N and model-shape runs use test doubles. No real model generation,
real NLI inference, or full N=7/N=250 inference run was performed because those
require model downloads/local model weights and external runtime resources.

## Decisions needed

1. **CV protocol:** CV folds and repeats are configurable, but defaults remain
   the historical 2 outer folds, 2 inner folds, and 1 repeat. Switching to
   repeated stratified 5-fold CV would change the experiment protocol and
   reported results; it was not applied.
2. **Dataset scope:** The loader currently implements only the TriviaQA
   `unfiltered.nocontext` validation split. Other datasets or splits fail
   explicitly and need implementation and a decision on their prompt/data
   handling.
3. **Model scope/revisions:** The pipeline supports local Transformers
   causal-LM models compatible with the extraction/generation APIs, with
   unquantized, 8-bit, 4-bit, and 4-bit NF4 double-quantized loading plus
   float16, bfloat16, or float32 compute dtypes. A revision cannot be recorded
   for an arbitrary local directory unless supplied or discoverable; model
   names remain the fallback identity for local checkpoints.
