import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RUN = r"C:\runs\chunk4\results\Qwen3-1.7B\trivia_qa\1000\c1b1c45c94e1e8a5"
H = RUN + r"\hidden_states\Qwen3-1.7B\predictor"
P = r"C:\runs\chunk5\dispersion\Qwen3-1.7B\post_token"
ids = np.load(H + r"\question_ids.npy", allow_pickle=False).astype(str).tolist()
wrong = 1 - np.load(H + r"\question_correct.npy").astype(int)
disp = np.load(P + r"\question_dispersion.npy").astype(float)
with open(RUN + r"\generations_clusters.json", encoding="utf-8") as f:
    sem = json.load(f)["questions"]
s = np.array([sem[i]["entropy_nats"] for i in ids])
print("dispersion shape:", disp.shape)
print("AUROC of dispersion alone (predicting wrong):", round(roc_auc_score(wrong, disp), 4))
print("Spearman(dispersion, semantic entropy):", round(spearmanr(disp, s)[0], 3))