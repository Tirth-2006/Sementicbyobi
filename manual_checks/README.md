# Manual integration checks

These scripts load real models or datasets (a local causal LM, DeBERTa-NLI, TriviaQA)
and are **not** part of the automated test suite. They are deliberately named
`check_*.py` so that pytest never collects or imports them, and CI never runs
them.

| Script | Needs |
|---|---|
| `check_nli.py` | Downloads `cross-encoder/nli-deberta-v3-small` |
| `check_local_model.py` | CUDA GPU, `UNCERTAINTY_MODEL_DIR` |
| `check_pipeline.py` | TriviaQA download, GPU, `UNCERTAINTY_MODEL_DIR` |

Run from the repository root. `check_local_model.py` inspects three questions
from an existing run, repeats the configured generation settings for live
timing/stop-token diagnostics, checks fp16/bf16 finiteness, and reports hidden
state storage estimates:

```bash
export UNCERTAINTY_MODEL_DIR=/path/to/local-model
python manual_checks/check_local_model.py \
  --generation-file results/<model>/<dataset>/<N>/<config_hash>/generations.json \
  --questions 3 \
  --target-questions 250
```

The offline unit tests live in `tests/` and run with `python -m pytest`.
