# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
"""
Logistic router terkalibrasi gold.
Fit P(err_joint) dari kombinasi 6 fitur (5 sinyal + text_len), evaluasi via 5-fold CV.

Usage:
    python logistic_router.py gold_signals.csv --perms 500
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def bootstrap_ci(y_true, y_score, n_boot=1000, seed=42):
    """Bootstrap CI 95% untuk AUROC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(roc_auc_score(y_true[idx], y_score[idx]))
    if not boots:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(boots)), float(lo), float(hi)


def permutation_pvalue(y_true, y_pred_oof, n_perms=500, seed=42):
    """Uji permutasi dua sisi untuk AUROC out-of-fold."""
    rng = np.random.default_rng(seed)
    actual = roc_auc_score(y_true, y_pred_oof)
    null = []
    for _ in range(n_perms):
        y_perm = rng.permutation(y_true)
        if len(np.unique(y_perm)) < 2:
            continue
        null.append(roc_auc_score(y_perm, y_pred_oof))
    null = np.array(null)
    p_left = (null <= actual).mean()
    p_right = (null >= actual).mean()
    return float(actual), float(2 * min(p_left, p_right))


def fit_router_cv(df, seed, n_splits=5):
    """Fit logistic router via 5-fold CV, return out-of-fold predictions."""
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
    oof_pred = np.zeros(len(y))

    for train_idx, test_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[train_idx])
        X_tr = scaler.transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])

        clf = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        )
        clf.fit(X_tr, y[train_idx])

        if len(np.unique(y[test_idx])) < 2:
            oof_pred[test_idx] = y[train_idx].mean()
        else:
            oof_pred[test_idx] = clf.predict_proba(X_te)[:, 1]

    return y, oof_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=str, help="Path ke gold_signals.csv")
    parser.add_argument("--perms", type=int, default=500,
                        help="Jumlah permutation test")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    print(f"Loaded: {len(df)} baris")
    print(f"Seeds: {sorted(df['seed'].unique())}")
    print("=" * 70)

    results = []
    for seed in sorted(df["seed"].unique()):
        sub = df[df["seed"] == seed].reset_index(drop=True)
        print(f"\n=== Seed {seed} ===")

        y, oof = fit_router_cv(sub, seed)
        mean_auc, lo, hi = bootstrap_ci(y, oof)
        actual, p = permutation_pvalue(y, oof, n_perms=args.perms)

        sig = "✓" if p < 0.05 else " "
        print(f"  {sig} Logistic router  AUROC={actual:.3f}  "
              f"CI=[{lo:.3f};{hi:.3f}]  p={p:.3f}")

        results.append({
            "seed": seed, "auroc": actual,
            "ci_lo": lo, "ci_hi": hi, "p_perm": p,
        })

    df_res = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("AGREGASI 4 SEED")
    print("=" * 70)
    print(f"  AUROC rerata : {df_res['auroc'].mean():.3f}")
    print(f"  AUROC SD     : {df_res['auroc'].std():.3f}")
    print(f"  p median     : {df_res['p_perm'].median():.3f}")
    print(f"  n_signif     : {(df_res['p_perm'] < 0.05).sum()} / 4")

    out = Path(args.csv).parent / "logistic_router_results.csv"
    df_res.to_csv(out, index=False)
    print(f"\n✅ Tersimpan: {out}")


if __name__ == "__main__":
    main()