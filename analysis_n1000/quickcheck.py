import json
import numpy as np
from sklearn.metrics import roc_auc_score

RUN = r"C:\runs\chunk4\results\Qwen3-1.7B\trivia_qa\1000\c1b1c45c94e1e8a5"

def load(name):
    with open(RUN + "\\" + name, encoding="utf-8") as f:
        return json.load(f)

corr = {q["question_id"]: q["correct"]
        for q in load("generations_low_temp_correctness.json")["questions"]}
cl = load("generations_clusters.json")["questions"]
assert set(corr) == set(cl), "question ID sets differ"
ids = sorted(corr)
y = np.array([corr[i] for i in ids])
h = np.array([cl[i]["entropy_nats"] for i in ids])

print("questions:", len(ids), "| correct:", int(y.sum()), f"({y.mean():.1%})")
print("semantic entropy AUROC (predicting wrong):", round(roc_auc_score(1 - y, h), 4))

feat = np.load(RUN + r"\hidden_states\Qwen3-1.7B\predictor\question_features.npy", mmap_mode="r")
print("features:", feat.shape, feat.dtype)
with open(RUN + r"\generations_token_entropy_question.csv", encoding="utf-8") as f:
    print(f.read().splitlines()[:2])