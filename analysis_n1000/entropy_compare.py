import csv, json
import numpy as np
from sklearn.metrics import roc_auc_score

RUN = r"C:\runs\chunk4\results\Qwen3-1.7B\trivia_qa\1000\c1b1c45c94e1e8a5"

with open(RUN + r"\generations_low_temp_correctness.json", encoding="utf-8") as f:
    corr = {q["question_id"]: q["correct"] for q in json.load(f)["questions"]}
with open(RUN + r"\generations_clusters.json", encoding="utf-8") as f:
    sem = {k: v["entropy_nats"] for k, v in json.load(f)["questions"].items()}
with open(RUN + r"\generations_token_entropy_question.csv", encoding="utf-8", newline="") as f:
    tok = {r["question_id"]: float(r["mean_token_entropy"]) for r in csv.DictReader(f)}

assert set(corr) == set(sem) == set(tok), "question ID sets differ"
ids = sorted(corr)
wrong = np.array([1 - corr[i] for i in ids])
s = np.array([sem[i] for i in ids])
t = np.array([tok[i] for i in ids])

auc_s, auc_t = roc_auc_score(wrong, s), roc_auc_score(wrong, t)

rng = np.random.default_rng(0)
n, B = len(ids), 10000
bs, bt = np.empty(B), np.empty(B)
for b in range(B):
    idx = rng.integers(0, n, n)
    bs[b] = roc_auc_score(wrong[idx], s[idx])
    bt[b] = roc_auc_score(wrong[idx], t[idx])
d = bs - bt

def ci(x):
    return np.percentile(x, [2.5, 97.5])

print(f"semantic entropy AUROC: {auc_s:.4f}  95% CI [{ci(bs)[0]:.4f}, {ci(bs)[1]:.4f}]")
print(f"token entropy AUROC:    {auc_t:.4f}  95% CI [{ci(bt)[0]:.4f}, {ci(bt)[1]:.4f}]")
print(f"difference (semantic - token): {auc_s - auc_t:+.4f}  95% CI [{ci(d)[0]:+.4f}, {ci(d)[1]:+.4f}]")
print(f"fraction of resamples with semantic > token: {(d > 0).mean():.3f}")