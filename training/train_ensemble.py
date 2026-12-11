# Training utilities and seed loops (verbatim; relies on config.py and Colab paths).


# ======================================================================
# [original notebook cell index 37]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 13 — Utilities training (dengan resume + metadata checkpoint)
# Perbaikan: simpan max_epochs & patience di checkpoint; deteksi mismatch
# ---------------------------------------------------------------------
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from torch.optim import AdamW

torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.enc = tokenizer(list(texts), truncation=True, padding=True,
                             max_length=max_len, return_tensors='pt')
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}, self.labels[i]

def _rng_state():
    return {
        'python': random.getstate(),
        'numpy':  np.random.get_state(),
        'torch':  torch.get_rng_state(),
        'cuda':   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

def _rng_restore(state):
    if state is None: return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])

def train_one_model(model_name, task, train_df, val_df, seed,
                    epochs=HYPER['max_epochs'],
                    patience=HYPER['patience'],
                    resume=True):
    label_list = EMOSI_LIST if task == 'emotion' else ASPECT_LIST
    lab2id = {l: i for i, l in enumerate(label_list)}
    col = 'label' if task == 'emotion' else 'aspect'

    resume_path = CKPT_DIR / f'{model_name}_{task}_seed{seed}_resume.pt'
    final_path  = CKPT_DIR / f'{model_name}_{task}_seed{seed}.pt'

    # ---- Fast-path: final checkpoint sudah ada ----
    if final_path.exists() and resume:
        data = torch.load(final_path, map_location='cpu')
        if data.get('done', True):
            saved_epochs = data.get('max_epochs', None)
            if saved_epochs is not None and saved_epochs != epochs:
                print(f"[WARN] {model_name} {task} seed{seed}: checkpoint dibuat "
                      f"dengan max_epochs={saved_epochs}, sekarang epochs={epochs}. "
                      f"Checkpoint dianggap valid — hapus manual jika ingin retrain.")
            print(f"[SKIP] {model_name} {task} seed{seed} sudah selesai "
                  f"(val F1={data['f1_val']:.4f})")
            return final_path, data['f1_val']

    tok = AutoTokenizer.from_pretrained(MODEL_CONFIGS[model_name])
    tr_ds = TextDataset(train_df['text_clean'], [lab2id[l] for l in train_df[col]], tok, HYPER['max_len'])
    va_ds = TextDataset(val_df['text_clean'],   [lab2id[l] for l in val_df[col]],   tok, HYPER['max_len'])
    tr_dl = DataLoader(tr_ds, batch_size=HYPER['batch'], shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=HYPER['batch'])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CONFIGS[model_name], num_labels=len(label_list)).to(device)
    opt = AdamW(model.parameters(), lr=HYPER['lr'], weight_decay=HYPER['wd'])
    total_steps = len(tr_dl) * epochs
    sched = get_linear_schedule_with_warmup(
        opt, int(total_steps * HYPER['warmup_ratio']), total_steps)

    start_epoch = 0
    best_f1, best_state, wait = -1, None, 0

    # ---- Resume dari checkpoint ----
    if resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        opt.load_state_dict(ckpt['optimizer_state'])
        sched.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_f1     = ckpt['best_f1']
        best_state  = ckpt['best_state']
        wait        = ckpt['wait']
        _rng_restore(ckpt.get('rng_state'))

        saved_epochs = ckpt.get('max_epochs', None)
        if saved_epochs is not None and saved_epochs != epochs:
            print(f"[WARN] {model_name} {task} seed{seed}: resume dari checkpoint "
                  f"dengan max_epochs={saved_epochs}, sekarang epochs={epochs}.")

        print(f"[RESUME] {model_name} {task} seed{seed} dari epoch {start_epoch} "
              f"(best_f1={best_f1:.4f})")

    try:
        for ep in range(start_epoch, epochs):
            model.train()
            for batch in tr_dl:
                x = {k: v.to(device) for k, v in batch[0].items()}
                y = batch[1].to(device)
                out = model(**x, labels=y)
                out.loss.backward(); opt.step(); sched.step(); opt.zero_grad()

            model.eval(); preds, gts = [], []
            with torch.no_grad():
                for batch in va_dl:
                    x = {k: v.to(device) for k, v in batch[0].items()}
                    logits = model(**x).logits.argmax(-1).cpu().numpy()
                    preds.extend(logits); gts.extend(batch[1].numpy())
            f1 = f1_score(gts, preds, average='macro', zero_division=0)

            if f1 > best_f1 + HYPER['min_delta']:
                best_f1 = f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            # ---- Simpan resume checkpoint setiap epoch ----
            torch.save({
                'model_state':     model.state_dict(),
                'optimizer_state': opt.state_dict(),
                'scheduler_state': sched.state_dict(),
                'epoch':           ep,
                'best_f1':         best_f1,
                'best_state':      best_state,
                'wait':            wait,
                'rng_state':       _rng_state(),
                'labels':          label_list,
                'done':            False,
                'max_epochs':      epochs,      # ← metadata baru
                'patience':        patience,    # ← metadata baru
            }, resume_path)

            print(f"  ep{ep+1} val_F1={f1:.4f} best={best_f1:.4f} wait={wait}")

            if wait >= patience:
                print(f"  early stop di epoch {ep+1}")
                break

    except KeyboardInterrupt:
        print(f"[INTERRUPT] {model_name} {task} seed{seed} — state tersimpan, "
              f"jalankan ulang cell untuk resume.")
        raise

    # ---- Simpan final checkpoint ----
    torch.save({
        'state':      best_state,
        'labels':     label_list,
        'f1_val':     best_f1,
        'done':       True,
        'max_epochs': epochs,       # ← metadata baru
        'patience':   patience,     # ← metadata baru
    }, final_path)

    if resume_path.exists():
        resume_path.unlink()

    print(f"[DONE] {model_name} {task} seed{seed} → val F1={best_f1:.4f}")
    return final_path, best_f1

def predict_all(ckpt_path, texts):
    data = torch.load(ckpt_path, map_location=device)
    model_name = ckpt_path.stem.split('_')[0]
    tok = AutoTokenizer.from_pretrained(MODEL_CONFIGS[model_name])
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CONFIGS[model_name], num_labels=len(data['labels'])).to(device)
    model.load_state_dict(data['state']); model.eval()
    ds = TextDataset(texts, [0]*len(texts), tok, HYPER['max_len'])
    dl = DataLoader(ds, batch_size=64)
    probs, preds = [], []
    with torch.no_grad():
        for batch in dl:
            x = {k: v.to(device) for k, v in batch[0].items()}
            logits = model(**x).logits
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            preds.append(logits.argmax(-1).cpu().numpy())
    return np.vstack(probs), np.concatenate(preds), data['labels']

def vote_ensemble(row, task, jurors, tiebreak_model):
    votes = [row[f'pred_{task}_{m}'] for m in jurors]
    c = Counter(votes); top = c.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        return top[0][0]
    return row[f'pred_{task}_{tiebreak_model}']

print("Trainer ready (resume-enabled, epochs/patience dari HYPER, "
      "metadata disimpan di checkpoint).")



# ======================================================================
# [original notebook cell index 41]
# ======================================================================
# CELL 15 — Train seed 42 (resume-aware)
train = pd.read_csv(OUTPUT_DIR / 'unified_train.csv')
val   = pd.read_csv(OUTPUT_DIR / 'unified_val.csv')

training_report = {}
for m in MODEL_CONFIGS:
    for task in ['emotion', 'aspect']:
        ckpt, f1 = train_one_model(m, task, train, val, SEED_MAIN, resume=True)
        training_report[f'{m}_{task}'] = float(f1)
        print(f"{m} {task} seed{SEED_MAIN}: val F1={f1:.4f}")
with open(RESULT_DIR / 'training_seed42.json','w') as f:
    json.dump(training_report, f, indent=2)



# ======================================================================
# [original notebook cell index 50]
# ======================================================================
# CELL 19 — Multi-seed training (resume-aware)
train = pd.read_csv(OUTPUT_DIR / 'unified_train.csv')
val   = pd.read_csv(OUTPUT_DIR / 'unified_val.csv')

for seed in [13, 27, 55]:
    rep = {}
    for m in MODEL_CONFIGS:
        for task in ['emotion', 'aspect']:
            ckpt, f1 = train_one_model(m, task, train, val, seed, resume=True)
            rep[f'{m}_{task}'] = float(f1)
    with open(RESULT_DIR / f'training_seed{seed}.json', 'w') as f:
        json.dump(rep, f, indent=2)
    print(f"Seed {seed} done.")

