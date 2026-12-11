# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
"""
Router analisis sinyal perutean pada gold_signals.csv.
Menghitung AUROC out-of-fold, CI bootstrap, permutation test per seed.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

# ============================================================
# KONFIGURASI
# ============================================================
ROOT = Path("/content/drive/MyDrive/EMOT")
OUTPUTS = ROOT / "outputs"
CSV_PATH = OUTPUTS / "gold_signals.csv"

N_BOOT = 1000
N_PERM = 1000
SEED_RNG = 42

# ============================================================
# HELPER
# ============================================================
def bootstrap_ci(y_true, y_score, n_boot=N_BOOT, seed=SEED_RNG):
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
        return (np.nan, np.nan, np.nan)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(np.mean(boots)), float(lo), float(hi)


def permutation_pvalue(y_true, y_score, n_perms=N_PERM, seed=SEED_RNG):
    """Uji permutasi dua sisi."""
    rng = np.random.default_rng(seed)
    actual = roc_auc_score(y_true, y_score)
    null = []
    for _ in range(n_perms):
        y_perm = rng.permutation(y_true)
        if len(np.unique(y_perm)) < 2:
            continue
        null.append(roc_auc_score(y_perm, y_score))
    null = np.array(null)
    p_left = (null <= actual).mean()
    p_right = (null >= actual).mean()
    p_two = 2 * min(p_left, p_right)
    return float(actual), float(p_two), float(null.mean()), float(null.std())


# ============================================================
# LOAD
# ============================================================
df = pd.read_csv(CSV_PATH)
print(f"Loaded: {len(df)} baris")
print(f"Seeds: {sorted(df['seed'].unique())}")
print("=" * 70)

# ============================================================
# SIGNAL DEFINITIONS
# ============================================================
# AUROC terhadap err_joint (kesalahan gabungan)
SIGNALS = {
    "Deadlock":    lambda d: d["deadlock"].values,
    "1-conf_emo":  lambda d: 1 - d["conf_emo"].values,
    "1-conf_asp":  lambda d: 1 - d["conf_asp"].values,
    "1-min":       lambda d: 1 - np.minimum(d["conf_emo"], d["conf_asp"]),
    "1-mean":      lambda d: 1 - (d["conf_emo"] + d["conf_asp"]) / 2,
}

# ============================================================
# ANALISIS PER SEED
# ============================================================
results = []

for seed in sorted(df["seed"].unique()):
    sub = df[df["seed"] == seed].reset_index(drop=True)
    y = sub["err_joint"].values

    print(f"\n=== Seed {seed} ===")
    print(f"  err_joint rate: {y.mean():.3f}")

    for name, fn in SIGNALS.items():
        s = fn(sub)
        mean_auc, lo, hi = bootstrap_ci(y, s)
        actual, p_two, null_mean, null_std = permutation_pvalue(y, s)

        results.append({
            "seed": seed,
            "signal": name,
            "auroc": actual,
            "ci_lo": lo,
            "ci_hi": hi,
            "p_perm": p_two,
            "null_mean": null_mean,
            "null_std": null_std,
        })

        sig = "✓" if p_two < 0.05 else " "
        print(f"  {sig} {name:12s}  AUROC={actual:.3f}  "
              f"CI=[{lo:.3f};{hi:.3f}]  p={p_two:.3f}")

# ============================================================
# AGREGASI
# ============================================================
df_res = pd.DataFrame(results)

print("\n" + "=" * 70)
print("AGREGASI RERATA 4 SEED")
print("=" * 70)

summary = df_res.groupby("signal").agg(
    auroc_mean=("auroc", "mean"),
    auroc_std=("auroc", "std"),
    ci_lo_min=("ci_lo", "min"),
    ci_hi_max=("ci_hi", "max"),
    p_median=("p_perm", "median"),
    n_signif=("p_perm", lambda x: (x < 0.05).sum()),
).round(3).sort_values("auroc_mean", ascending=False)

print(summary.to_string())

# Simpan
out_csv = OUTPUTS / "gold_router_results.csv"
df_res.to_csv(out_csv, index=False)
summary.to_csv(OUTPUTS / "gold_router_summary.csv")
print(f"\n✅ Tersimpan: {out_csv}")
print(f"✅ Tersimpan: {OUTPUTS / 'gold_router_summary.csv'}")