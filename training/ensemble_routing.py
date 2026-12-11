# Voting, primary-juror choice, ensemble + routing (deadlock OR confidence < 5th percentile of validation).


# ======================================================================
# [original notebook cell index 59]
# ======================================================================
def vote_ensemble(row, task, jurors, tiebreak_model):
    votes = [row[f'pred_{task}_{m}'] for m in jurors]
    c = Counter(votes); top = c.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        return top[0][0]
    return row[f'pred_{task}_{tiebreak_model}']

def route_row(row, thr_e, thr_a, use_conf=True, use_dead=True):
    lowconf  = (row['conf_emotion_avg'] < thr_e) or (row['conf_aspect_avg'] < thr_a) if use_conf else False
    deadlock = row['n_disagree'] >= 1 if use_dead else False
    return 'expert' if (lowconf or deadlock) else 'auto'
print("Helpers ready.")



# ======================================================================
# [original notebook cell index 45]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 17 — Primary Juror (F1 Validation + Case A/B)
# ---------------------------------------------------------------------
f1_val_dict = {}
for m in MODEL_CONFIGS:
    for task in ['emotion', 'aspect']:
        ckpt = CKPT_DIR / f'{m}_{task}_seed{SEED_MAIN}.pt'
        data = torch.load(ckpt, map_location='cpu')
        f1_val_dict[f'{m}_{task}'] = float(data['f1_val'])

f1_combined = {m: (f1_val_dict[f'{m}_emotion'] + f1_val_dict[f'{m}_aspect']) / 2
               for m in MODEL_CONFIGS}
primary_juror = max(f1_combined, key=f1_combined.get)

pairs = [(a, b) for i, a in enumerate(MODEL_CONFIGS)
                 for b in list(MODEL_CONFIGS)[i+1:]]
pair_score = {f'{a}+{b}': (f1_combined[a] + f1_combined[b]) / 2 for a, b in pairs}
selected_pair = max(pair_score, key=pair_score.get)

pair_members = selected_pair.split('+')
if primary_juror in pair_members:
    case_type, tie_break_winner = 'A', primary_juror
else:
    case_type = 'B'
    tie_break_winner = max(pair_members, key=lambda m: f1_combined[m])

locking = {
    'primary_juror': primary_juror,
    'f1_combined_val': f1_combined,
    'f1_val_source': 'validation_set_seed42',
    'selected_pair': selected_pair,
    'pair_scores': pair_score,
    'case': case_type,
    'tie_break_winner': tie_break_winner,
    'seed_locked': 42
}
with open(RESULT_DIR / 'ablation_config4_locking.json', 'w') as f:
    json.dump(locking, f, indent=2)
print(f"Primary juror: {primary_juror}")
print(f"Pair: {selected_pair} | Case: {case_type} | Tie-break: {tie_break_winner}")
print(f"F1_combined (val): {f1_combined}")



# ======================================================================
# [original notebook cell index 47]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 18 — Ensemble + Routing Seed 42 + Simpan Threshold
# ---------------------------------------------------------------------
train = pd.read_csv(OUTPUT_DIR / 'unified_train.csv')
val   = pd.read_csv(OUTPUT_DIR / 'unified_val.csv')
test  = pd.read_csv(OUTPUT_DIR / 'unified_test.csv')

def attach_preds(df, seed):
    for m in MODEL_CONFIGS:
        for task in ['emotion', 'aspect']:
            ckpt = CKPT_DIR / f'{m}_{task}_seed{seed}.pt'
            probs, preds, labs = predict_all(ckpt, df['text_clean'])
            df[f'pred_{task}_{m}'] = [labs[i] for i in preds]
            df[f'conf_{task}_{m}'] = probs.max(axis=1)
    return df

df_all = pd.concat([train, val, test], ignore_index=True).drop_duplicates('text_clean')
train_txts, val_txts, test_txts = (set(train['text_clean']),
                                    set(val['text_clean']),
                                    set(test['text_clean']))
df_all['subset'] = 'unknown'
df_all.loc[df_all['text_clean'].isin(train_txts), 'subset'] = 'train'
df_all.loc[df_all['text_clean'].isin(val_txts),   'subset'] = 'val'
df_all.loc[df_all['text_clean'].isin(test_txts),  'subset'] = 'test'

df_all = attach_preds(df_all, SEED_MAIN)

jurors = list(MODEL_CONFIGS.keys())
for task in ['emotion', 'aspect']:
    df_all[f'pred_{task}_ENSEMBLE'] = df_all.apply(
        lambda r: vote_ensemble(r, task, jurors, primary_juror), axis=1)
    df_all[f'conf_{task}_avg'] = df_all[[f'conf_{task}_{m}' for m in jurors]].mean(axis=1)
    df_all[f'ndistinct_{task}'] = df_all[[f'pred_{task}_{m}' for m in jurors]].nunique(axis=1)

df_all['n_disagree'] = (df_all['ndistinct_emotion'] - 1) + (df_all['ndistinct_aspect'] - 1)
df_all['deadlock']   = df_all['n_disagree'] >= 1

df_val = df_all[df_all['subset'] == 'val']
THR_EMO_VAL = df_val['conf_emotion_avg'].quantile(0.05)
THR_ASP_VAL = df_val['conf_aspect_avg'].quantile(0.05)

with open(RESULT_DIR / 'threshold_p5.json', 'w') as f:
    json.dump({'thr_emo_val': float(THR_EMO_VAL),
               'thr_asp_val': float(THR_ASP_VAL),
               'source': 'validation_set', 'seed': 42}, f, indent=2)
print(f"THR_EMO_VAL={THR_EMO_VAL:.4f}, THR_ASP_VAL={THR_ASP_VAL:.4f}")

df_all['lowconf'] = ((df_all['conf_emotion_avg'] < THR_EMO_VAL) |
                     (df_all['conf_aspect_avg']  < THR_ASP_VAL))
df_all['route'] = np.where(~df_all['deadlock'] & ~df_all['lowconf'],
                           'auto', 'expert')
df_all.to_csv(OUTPUT_DIR / 'data_with_confidence_seed42.csv', index=False)
df_all.to_csv(OUTPUT_DIR / 'data_with_confidence.csv', index=False)
print(df_all['route'].value_counts())



# ======================================================================
# [original notebook cell index 52]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 20 — Ensemble + Routing per Seed
# ---------------------------------------------------------------------
train = pd.read_csv(OUTPUT_DIR / 'unified_train.csv')
val   = pd.read_csv(OUTPUT_DIR / 'unified_val.csv')
test  = pd.read_csv(OUTPUT_DIR / 'unified_test.csv')

for seed in [13, 27, 55]:
    df_all = pd.concat([train, val, test], ignore_index=True).drop_duplicates('text_clean')
    train_txts, val_txts, test_txts = (set(train['text_clean']),
                                        set(val['text_clean']),
                                        set(test['text_clean']))
    df_all['subset'] = 'unknown'
    df_all.loc[df_all['text_clean'].isin(train_txts), 'subset'] = 'train'
    df_all.loc[df_all['text_clean'].isin(val_txts),   'subset'] = 'val'
    df_all.loc[df_all['text_clean'].isin(test_txts),  'subset'] = 'test'
    df_all = attach_preds(df_all, seed)

    jurors = list(MODEL_CONFIGS.keys())
    for task in ['emotion', 'aspect']:
        df_all[f'pred_{task}_ENSEMBLE'] = df_all.apply(
            lambda r: vote_ensemble(r, task, jurors, primary_juror), axis=1)
        df_all[f'conf_{task}_avg'] = df_all[[f'conf_{task}_{m}' for m in jurors]].mean(axis=1)
        df_all[f'ndistinct_{task}'] = df_all[[f'pred_{task}_{m}' for m in jurors]].nunique(axis=1)
    df_all['n_disagree'] = (df_all['ndistinct_emotion'] - 1) + (df_all['ndistinct_aspect'] - 1)
    df_all['deadlock']   = df_all['n_disagree'] >= 1

    df_val = df_all[df_all['subset'] == 'val']
    thr_e = df_val['conf_emotion_avg'].quantile(0.05)
    thr_a = df_val['conf_aspect_avg'].quantile(0.05)
    df_all['lowconf'] = (df_all['conf_emotion_avg'] < thr_e) | (df_all['conf_aspect_avg'] < thr_a)
    df_all['route'] = np.where(~df_all['deadlock'] & ~df_all['lowconf'], 'auto', 'expert')

    df_all.to_csv(OUTPUT_DIR / f'data_with_confidence_seed{seed}.csv', index=False)
    print(f"Seed {seed} ensemble + routing done.")

