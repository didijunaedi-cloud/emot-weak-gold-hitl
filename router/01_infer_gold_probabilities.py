# Extracted verbatim from notebook Inference_probabilitas.ipynb (Colab paths /content/drive/MyDrive/EMOT must be adapted).
"""
Inference probabilitas softmax 24 model pada 100 sampel gold.
FIX: unwrap checkpoint {"state": ..., "labels": ..., dll.}

Output: outputs/probs_{MODEL}_{task}_seed{SEED}.npy  (24 file)
"""


import numpy as np
import pandas as pd
import torch
import time
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# KONFIGURASI
# ============================================================
ROOT = Path("/content/drive/MyDrive/EMOT")
CKPT = ROOT / "checkpoints"
ANNOT = ROOT / "annotations"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

if not ROOT.exists():
    raise FileNotFoundError(f"Folder EMOT tidak ditemukan: {ROOT}")

SEEDS = [42, 13, 27, 55]
MODELS = ["INDOBERT", "INDOROBERTA", "DISTILBERT"]
HF_NAMES = {
    "INDOBERT":    "indobenchmark/indobert-base-p1",
    "INDOROBERTA": "cahya/roberta-base-indonesian-522M",
    "DISTILBERT":  "distilbert-base-multilingual-cased",
}
TASKS = {
    "emotion": {"n_labels": 7, "code": "emo"},
    "aspect":  {"n_labels": 5, "code": "asp"},
}
MAX_LEN = 128
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
print(f"ROOT: {ROOT}")
print("=" * 60)

# ============================================================
# LOAD GOLD
# ============================================================
gold = pd.read_csv(ANNOT / "gold_consensus.csv")
texts = gold["text_clean"].astype(str).tolist()
n_gold = len(texts)
print(f"Gold: {n_gold} sampel")
print("=" * 60)

# ============================================================
# HELPER: LOAD CHECKPOINT DENGAN UNWRAP
# ============================================================
def load_checkpoint(path, device):
    """
    Load checkpoint yang mungkin berbentuk:
      - state_dict langsung, atau
      - dict dengan key 'state' (metadata training).
    Return: (state_dict, metadata)
    """
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state" in ckpt:
        state = ckpt["state"]
        meta = {k: v for k, v in ckpt.items() if k != "state"}
        return state, meta
    return ckpt, {}

# ============================================================
# INFERENCE LOOP
# ============================================================
total = len(SEEDS) * len(MODELS) * len(TASKS)
done = 0
t_start = time.time()

for seed in SEEDS:
    for model_name in MODELS:
        for task_name, task_cfg in TASKS.items():
            ckpt_path = CKPT / f"{model_name}_{task_name}_seed{seed}.pt"
            out_path = OUTPUTS / f"probs_{model_name}_{task_cfg['code']}_seed{seed}.npy"

            if out_path.exists():
                print(f"[{done+1:2d}/{total}] ⏭️  {out_path.name} (sudah ada)")
                done += 1
                continue

            if not ckpt_path.exists():
                print(f"[{done+1:2d}/{total}] ⚠️  {ckpt_path.name} TIDAK ADA — skip")
                done += 1
                continue

            t0 = time.time()
            print(f"[{done+1:2d}/{total}] {model_name} {task_name} seed{seed}...",
                  end=" ", flush=True)

            hf_name = HF_NAMES[model_name]
            tokenizer = AutoTokenizer.from_pretrained(hf_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                hf_name, num_labels=task_cfg["n_labels"]
            )

            # --- FIX: unwrap checkpoint ---
            state, meta = load_checkpoint(ckpt_path, DEVICE)
            model.load_state_dict(state)
            model.to(DEVICE).eval()

            probs_list = []
            with torch.no_grad():
                for i in range(0, n_gold, BATCH):
                    batch = texts[i:i+BATCH]
                    enc = tokenizer(
                        batch, truncation=True, padding=True,
                        max_length=MAX_LEN, return_tensors="pt",
                    ).to(DEVICE)
                    logits = model(**enc).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    probs_list.append(probs)

            probs = np.concatenate(probs_list, axis=0)
            np.save(out_path, probs)

            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            elapsed = time.time() - t0
            f1_meta = meta.get("f1_val", "—")
            print(f"✅ {probs.shape}  ({elapsed:.1f}s)  f1_val={f1_meta}")
            done += 1

# ============================================================
# VERIFIKASI
# ============================================================
print("\n" + "=" * 60)
print("VERIFIKASI")
print("=" * 60)

expected_files = [
    f"probs_{m}_{t['code']}_seed{s}.npy"
    for s in SEEDS for m in MODELS for t in TASKS.values()
]
missing = [f for f in expected_files if not (OUTPUTS / f).exists()]

if missing:
    print(f"❌ {len(missing)} file tidak tersimpan:")
    for f in missing:
        print(f"   - {f}")
else:
    print(f"✅ Semua {len(expected_files)} file tersimpan")
    sample = np.load(OUTPUTS / "probs_INDOBERT_emo_seed42.npy")
    print(f"\nContoh: probs_INDOBERT_emo_seed42.npy")
    print(f"  Shape: {sample.shape}  (harapan: (100, 7))")
    print(f"  Baris ke-0: {sample[0].round(3)}")
    print(f"  Jumlah per baris: {sample[0].sum():.6f}  (harapan: 1.0)")

t_total = time.time() - t_start
print(f"\n⏱️  Total waktu: {t_total/60:.1f} menit")
print(f"📁 Output folder: {OUTPUTS}")