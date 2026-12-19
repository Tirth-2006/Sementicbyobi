# Post-Token Dispersion Predictive Evaluation

| Configuration | AUROC | AURAC | Spearman | Accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| semantic_entropy | 0.837647 | 0.434317 | -0.500346 | 0.811000 | 0.579065 |
| token_entropy | 0.819171 | 0.446285 | -0.472873 | 0.812000 | 0.497326 |
| semantic_plus_token_entropy | 0.850595 | 0.458615 | -0.519429 | 0.805000 | 0.559819 |
| semantic_plus_token_entropy_plus_post_token_dispersion | 0.851207 | 0.465319 | -0.520336 | 0.802000 | 0.558036 |

## Paired difference

Difference is extended configuration minus semantic + token entropy.

```json
{
  "comparison": "semantic_plus_token_entropy_plus_post_token_dispersion minus semantic_plus_token_entropy",
  "resamples": 2000,
  "random_seed": 20261106,
  "confidence_intervals_95": {
    "auroc_incorrect": [
      -0.0025099995976965465,
      0.003631163212997101
    ],
    "aurac": [
      -0.0044916905944886246,
      0.016016595546872455
    ],
    "spearman_uncertainty_vs_correct": [
      -0.005393733402748212,
      0.0037346210861211636
    ],
    "accuracy_at_0_5": [
      -0.008000000000000007,
      0.0020000000000000018
    ],
    "precision_at_0_5": [
      -0.02494785460457923,
      0.0030538698703997586
    ],
    "recall_at_0_5": [
      0.0,
      0.012987012987012991
    ],
    "f1_at_0_5": [
      -0.00976497614408045,
      0.006850261624158998
    ]
  },
  "valid_samples": {
    "auroc_incorrect": 2000,
    "aurac": 2000,
    "spearman_uncertainty_vs_correct": 2000,
    "accuracy_at_0_5": 2000,
    "precision_at_0_5": 2000,
    "recall_at_0_5": 2000,
    "f1_at_0_5": 2000
  },
  "undefined_samples": {
    "auroc_incorrect": 0,
    "aurac": 0,
    "spearman_uncertainty_vs_correct": 0,
    "accuracy_at_0_5": 0,
    "precision_at_0_5": 0,
    "recall_at_0_5": 0,
    "f1_at_0_5": 0
  }
}
```

All preprocessing was fitted within training folds. The four configurations used identical outer and inner split seeds.
