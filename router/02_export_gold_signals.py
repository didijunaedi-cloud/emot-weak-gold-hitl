# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
"""
Ekspor gold_signals.csv dari probabilitas .npy + gold_consensus.csv.

Output: outputs/gold_signals.csv
Kolom: id, seed, err_joint, conf_emo, conf_asp, deadlock, text_len
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# KONFIGURASI
# ============================================================
ROOT = Path("/content/drive/MyDrive/EMOT")
OUTPUTS = ROOT / "outputs"
ANNOT = ROOT / "annotations"

SEEDS = [42, 13, 27, 55]
MODELS = ["INDOBERT", "INDOROBERTA", "DISTILBERT"]  # index 0 = tie-break
TASKS = ["emo", "asp"]

LABEL2IDX = {
    "emo": {
        "MARAH": 0, "SEDIH": 1, "TAKUT": 2, "SENANG": 3,
        "CINTA": 4, "TERKEJUT": 5, "NETRAL": 6,
    },
    "asp": {
        "PERFORMA_BATERAI": 0, "KEMUDAHAN_CHARGING": 1,
        "HARGA_SUBSIDI": 2, "INFRASTRUKTUR": 3, "AFTERSALES": 4,
    },
}
GOLD_COL = {"emo": "emotion_gold", "asp": "aspect_gold"}
ID_COL = "sample_id"

# ============================================================
# LOAD PROBS
# ============================================================
def load_probs(seed, model, task):
    p = OUTPUTS / f"probs_{model}_{task}_seed{seed}.npy"
    if not p.exists():
        raise FileNotFoundError(f"Tidak ada: {p}")
    return np.load(p)

# ============================================================
# MAIN
# ============================================================
def main():
    gold = pd.read_csv(ANNOT / "gold_consensus.csv")
    print(f"Gold: {len(gold)} baris")
    if ID_COL not in gold.columns:
        raise ValueError(f"Kolom {ID_COL} tidak ada. Tersedia: {gold.columns.tolist()}")

    rows = []
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        out = pd.DataFrame({
            "id": gold[ID_COL].astype(str).to_numpy(),
            "seed": seed,
        })

        for task in TASKS:
            probs = np.stack(
                [load_probs(seed, m, task) for m in MODELS], axis=0
            )  # (3, n, C)
            preds = probs.argmax(-1)  # (3, n)
            n, C = preds.shape[1], probs.shape[-1]

            # Hard voting + tie-break ke model indeks 0 (INDOBERT)
            votes = np.array([
                np.bincount(preds[:, j], minlength=C) for j in range(n)
            ])  # (n, C)
            ens = np.where(
                votes.max(axis=1) >= 2,
                votes.argmax(axis=1),
                preds[0],
            )

            # Keyakinan: rerata max-prob 3 juri
            conf = probs.max(-1).mean(axis=0)
            # Jumlah label unik antar juri
            nd = np.array([len(set(preds[:, j])) for j in range(n)])

            # Gold -> indeks
            gold_labels = gold[GOLD_COL[task]].astype(str).str.strip().str.upper()
            gold_idx = gold_labels.map(LABEL2IDX[task])
            if gold_idx.isna().any():
                bad = gold_labels[gold_idx.isna()].unique()
                raise ValueError(f"Label gold tidak dikenali ({task}): {bad}")
            err = (ens != gold_idx.to_numpy()).astype(int)

            out[f"conf_{task}"] = conf
            out[f"nd_{task}"] = nd
            out[f"err_{task}"] = err

        out["deadlock"] = (((out["nd_emo"] - 1) + (out["nd_asp"] - 1)) >= 1).astype(int)
        out["err_joint"] = (out["err_emo"] | out["err_asp"]).astype(int)
        out["text_len"] = gold["text_clean"].astype(str).str.len().to_numpy()

        rows.append(out)

        err_rate = out["err_joint"].mean()
        deadlock_rate = out["deadlock"].mean()
        print(f"  err_joint = {err_rate:.3f}   deadlock = {deadlock_rate:.3f}")

    cols = ["id", "seed", "err_joint", "conf_emo", "conf_asp",
            "deadlock", "text_len"]
    df = pd.concat(rows)[cols]
    out_path = OUTPUTS / "gold_signals.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✅ Tersimpan: {out_path}  ({len(df)} baris)")

    # Verifikasi cepat
    seed42 = df[df["seed"] == 42]
    e42 = seed42["err_joint"].mean()
    print(f"\nSeed 42 err_joint = {e42:.3f}  (harapan ≈ 0.830)")
    if abs(e42 - 0.830) > 0.02:
        print("⚠️  Tidak cocok. Cek: pemetaan label, urutan baris, tie-break.")

if __name__ == "__main__":
    main()