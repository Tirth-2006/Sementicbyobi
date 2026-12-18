# Qwen3-1.7B, TriviaQA, N=1000, 4-bit NF4 (commit 2d58437), 241/1000 correct
| score | AUROC | 95% CI |
| semantic entropy | 0.8404 | 0.8135-0.8650 |
| mean token entropy | 0.8197 | 0.7890-0.8491 |
| semantic - token | +0.0207 | -0.0019 to +0.0437 |
| entropy-only LR (sem+tok), exploratory | 0.8494 | 0.8226-0.8740 |
| probe L21 mean (primary) | 0.7968 | 0.7648-0.8265 |
| probe L14 mean / L28 mean | 0.7791 / 0.7770 | |
| probe L14 last / L21 last / L28 last | 0.7735 / 0.7747 / 0.7383 | |
| stacked (entropy + L21 mean probe) | 0.8554 | 0.8285-0.8794 |
| stacked - entropy-only | +0.0060 | -0.0008 to +0.0127 |
Sensitivity (C grid to 5e-5): unchanged to 4 decimals for 4 probes; L28 mean 0.7694, L28 last 0.7277;
stacked - entropy-only +0.0060 [-0.0009, +0.0127].
Caveats: 4-bit; one model and dataset; probe features average 10 sampled answers.
sklearn <version>, numpy <version>.