# Analysis plan (written 14 Dec 2026, before any hidden-state evaluation)

## Data
- Qwen3-1.7B, TriviaQA unfiltered.nocontext validation sample, N=1000.
- Per question: 10 answers at T=1.0 plus one low-temperature (T=0.1) answer; 5-shot prompt.
- 4-bit NF4 (double quantization), fp16 compute. Kaggle T4, code commit 2d58437,
  model revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e,
  torch 2.11.0+cu130, transformers 5.20.2.
- Label: low-temperature answer is correct by normalized exact match against any
  TriviaQA alias. 241/1000 correct. Positive class = incorrect answer.

## Confirmatory analyses
1. AUROC of semantic entropy and of mean token entropy, 95% question-level
   bootstrap CIs, and a paired bootstrap for their difference.
2. Hidden-state probe: standardized logistic regression, L2, C chosen by inner CV,
   on question-level features. Primary config: hidden-state index 21, mean pooling.
   Secondary configs: indices 14, 21, 28 with mean and last pooling.
   Repeated stratified 5-fold CV, identical splits for all configs.
3. Added value of the probe: entropy-only model vs entropy + out-of-fold probe
   score (stacking, nested CV), paired bootstrap of the AUROC difference.

## Exploratory (reported as exploratory)
- Full 29x4 layer-pooling screen; dispersion features; comparison with the
  100-question laptop run; comparison with an fp16 run.

## Rules
- No analysis, config or threshold is changed after seeing hidden-state results.
  Any deviation is listed below with its date.
- Everything from this run is labelled 4-bit NF4.

## Deviations
14 Dec 2026: median C sat at the lower grid edge for all probes after seeing results; ran an
extended-grid sensitivity analysis (grid down to 5e-5). Pre-registered results remain primary.