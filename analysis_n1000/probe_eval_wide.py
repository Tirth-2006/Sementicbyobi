import csv, json, time
import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RUN = r"C:\runs\chunk4\results\Qwen3-1.7B\trivia_qa\1000\c1b1c45c94e1e8a5"
H = RUN + r"\hidden_states\Qwen3-1.7B\predictor"
CS = [0.00005, 0.0001, 0.0005, 0.005, 0.05, 0.5]
REPEATS, BOOT = 3, 2000
CONFIGS = [(21, "mean"), (14, "mean"), (28, "mean"), (14, "last"), (21, "last"), (28, "last")]

ids = np.load(H + r"\question_ids.npy", allow_pickle=False).astype(str).tolist()
wrong = 1 - np.load(H + r"\question_correct.npy").astype(int)
with open(H + r"\metadata.json", encoding="utf-8") as f:
    pools = json.load(f)["pooling_strategies"]
feats = np.load(H + r"\question_features.npy", mmap_mode="r")
with open(RUN + r"\generations_clusters.json", encoding="utf-8") as f:
    sem = {k: v["entropy_nats"] for k, v in json.load(f)["questions"].items()}
with open(RUN + r"\generations_token_entropy_question.csv", encoding="utf-8", newline="") as f:
    tok = {r["question_id"]: float(r["mean_token_entropy"]) for r in csv.DictReader(f)}
ent = np.array([[sem[i], tok[i]] for i in ids])
n = len(ids)
print("questions:", n, "| wrong:", int(wrong.sum()), "| pooling order:", pools)

splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=0).split(np.zeros(n), wrong))

def probe():
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=CS, cv=5, scoring="roc_auc", max_iter=2000, n_jobs=-1))

scores, chosen = {}, {}
for ci, (layer, pool) in enumerate(CONFIGS):
    X = np.asarray(feats[:, layer, pools.index(pool), :], dtype=np.float64)
    P = np.zeros((REPEATS, n)); Cs = []
    if ci == 0:
        E = np.zeros((REPEATS, n)); S = np.zeros((REPEATS, n))
    t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        r = k // 5
        m = probe().fit(X[tr], wrong[tr])
        C = float(m[-1].C_[0]); Cs.append(C)
        P[r, te] = m.predict_proba(X[te])[:, 1]
        if ci == 0:  # primary config: entropy-only vs entropy + probe (stacking)
            oof = cross_val_predict(
                make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)),
                X[tr], wrong[tr], cv=StratifiedKFold(5, shuffle=True, random_state=1),
                method="decision_function")
            em = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(ent[tr], wrong[tr])
            E[r, te] = em.predict_proba(ent[te])[:, 1]
            sm = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
                np.column_stack([ent[tr], oof]), wrong[tr])
            S[r, te] = sm.predict_proba(np.column_stack([ent[te], m.decision_function(X[te])]))[:, 1]
    name = f"probe L{layer} {pool}"
    scores[name] = P.mean(0); chosen[name] = float(np.median(Cs))
    print(f"done {name} in {time.time()-t0:.0f}s, median C {chosen[name]}", flush=True)
    if ci == 0:
        scores["entropy-only LR (sem+tok)"] = E.mean(0)
        scores["stacked: entropy + probe L21 mean"] = S.mean(0)

scores["semantic entropy (raw)"] = ent[:, 0]
scores["token entropy (raw)"] = ent[:, 1]

rng = np.random.default_rng(0)
idxs = [rng.integers(0, n, n) for _ in range(BOOT)]
boots = {k: np.array([roc_auc_score(wrong[i], v[i]) for i in idxs]) for k, v in scores.items()}

print()
for k, v in scores.items():
    lo, hi = np.percentile(boots[k], [2.5, 97.5])
    print(f"{k:38s} AUROC {roc_auc_score(wrong, v):.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

def diff(a, b):
    d = boots[a] - boots[b]; lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{a} - {b}: {roc_auc_score(wrong, scores[a]) - roc_auc_score(wrong, scores[b]):+.4f}"
          f"  CI [{lo:+.4f}, {hi:+.4f}]  P(diff>0)={np.mean(d > 0):.3f}")

print()
diff("stacked: entropy + probe L21 mean", "entropy-only LR (sem+tok)")
diff("entropy-only LR (sem+tok)", "semantic entropy (raw)")
json.dump({k: float(roc_auc_score(wrong, v)) for k, v in scores.items()},
          open(r"C:\runs\probe_results_wide.json", "w"), indent=1)