# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

OUT = Path("/content/drive/MyDrive/EMOT/outputs")
df = pd.read_csv(OUT / "gold_signals.csv")

def fit_router_cv(df, seed, n_splits=5):
    X = np.column_stack([
        df["deadlock"].values,
        1 - df["conf_emo"].values,
        1 - df["conf_asp"].values,
        1 - np.minimum(df["conf_emo"], df["conf_asp"]).values,
        1 - (df["conf_emo"] + df["conf_asp"]).values / 2,
        df["text_len"].values,
    ])
    y = df["err_joint"].values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                                 random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        if len(np.unique(y[te])) < 2:
            oof[te] = y[tr].mean()
        else:
            oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return y, oof

# Seed 42
sub = df[df["seed"] == 42].reset_index(drop=True)
y, oof = fit_router_cv(sub, seed=42)
actual = roc_auc_score(y, oof)

print(f"AUROC seed 42 = {actual:.3f}")
print("Permutation p-value across 10 different RNG seeds:")
ps = []
for rng_seed in range(10):
    rng = np.random.default_rng(rng_seed)
    null = []
    for _ in range(500):
        y_perm = rng.permutation(y)
        if len(np.unique(y_perm)) < 2:
            continue
        null.append(roc_auc_score(y_perm, oof))
    null = np.array(null)
    p = 2 * min((null <= actual).mean(), (null >= actual).mean())
    ps.append(p)
    print(f"  rng_seed={rng_seed}: p = {p:.3f}")

print(f"\nRentang p: [{min(ps):.3f}; {max(ps):.3f}]")
print(f"Median p:  {np.median(ps):.3f}")