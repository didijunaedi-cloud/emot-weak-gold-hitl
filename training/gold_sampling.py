# Gold sample selection (weighted quota + same-emotion swap).


# ======================================================================
# [original notebook cell index 30]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 11 — Gold sampling (kuota berbasis bobot + same-emotion swap)
# Perbaikan: random_state unik per kelas emosi + metadata lengkap
# ---------------------------------------------------------------------
test = pd.read_csv(OUTPUT_DIR / 'unified_test.csv')

# ---------------------------------------------------------------------
# Tahap A — Kuota berbasis BOBOT saja (sesuai §3.3.3)
# ---------------------------------------------------------------------
weights = {'TAKUT': 1.5, 'CINTA': 1.5, 'NETRAL': 0.5}

def compute_quota(weights, N, emosi_list, test_df):
    """
    Hitung kuota per kelas emosi dengan:
      1) q_e = round(w_e / Σw_e × N) — sesuai metodologi §3.3.3
      2) Largest Remainder Method agar total = N persis
      3) Batasan pool: jika pool < quota, reduksi ke ukuran pool
    """
    w_sum = sum(weights.get(e, 1.0) for e in emosi_list)

    ideal = {e: weights.get(e, 1.0) / w_sum * N for e in emosi_list}

    quota = {e: int(np.floor(ideal[e])) for e in emosi_list}
    remainder = {e: ideal[e] - quota[e] for e in emosi_list}

    deficit = N - sum(quota.values())
    sorted_by_remainder = sorted(emosi_list, key=lambda e: -remainder[e])
    for i in range(deficit):
        quota[sorted_by_remainder[i]] += 1

    pool_sizes = {e: int((test_df['label'] == e).sum()) for e in emosi_list}
    for e in emosi_list:
        if pool_sizes[e] < quota[e]:
            print(f"  ⚠️ Pool {e} hanya {pool_sizes[e]} < quota {quota[e]} — "
                  f"reduksi kuota ke {pool_sizes[e]}")
            quota[e] = pool_sizes[e]

    return quota, pool_sizes

quota, pool_sizes = compute_quota(weights, GOLD_N, EMOSI_LIST, test)
total_quota = sum(quota.values())

print("=== Tahap A — Kuota berbasis bobot ===")
print(f"{'Kelas':<12} {'Bobot':>6} {'Kuota':>6} {'Pool':>8}")
for e in EMOSI_LIST:
    print(f"{e:<12} {weights.get(e, 1.0):>6.2f} {quota[e]:>6} {pool_sizes[e]:>8}")
print(f"{'TOTAL':<12} {'':>6} {total_quota:>6} {sum(pool_sizes.values()):>8}")

if total_quota < GOLD_N:
    print(f"\n⚠️ Total kuota {total_quota} < N={GOLD_N} karena keterbatasan pool.")
    print("   Gold set akan lebih kecil dari N.")

# ---------------------------------------------------------------------
# Sampling sesuai kuota — dengan random_state unik per kelas (SEED + i)
# ---------------------------------------------------------------------
selected = []
for i, e in enumerate(EMOSI_LIST):
    pool = test[test['label'] == e]
    n_take = min(quota[e], len(pool))
    if n_take > 0:
        selected.append(
            pool.sample(n=n_take, random_state=SEED + i)
        )

gold = (pd.concat(selected)
          .drop_duplicates('text_clean')
          .reset_index(drop=True))

# Jika total > N (kasus langka karena dedup), potong dari kelas terbanyak
if len(gold) > GOLD_N:
    print(f"\n⚠️ Setelah dedup, gold = {len(gold)} > N={GOLD_N} — trim.")
    vc = gold['label'].value_counts()
    while len(gold) > GOLD_N:
        top = vc.idxmax()
        drop_candidate = gold[gold['label'] == top].sample(1, random_state=SEED)
        gold = gold.drop(drop_candidate.index).reset_index(drop=True)
        vc = gold['label'].value_counts()

print(f"\n=== Setelah sampling: gold n = {len(gold)} ===")
print(gold['label'].value_counts())

# ---------------------------------------------------------------------
# Tahap B — Same-emotion swap untuk aspek under-represented (sesuai §3.3.3)
# ---------------------------------------------------------------------
asp_vc = gold['aspect'].value_counts()
swaps = 0
swap_log = []

for a in ASPECT_LIST:
    while asp_vc.get(a, 0) < 2 and swaps < GOLD_MAX_SWAP:
        over = asp_vc.idxmax()
        cand = gold[gold['aspect'] == over]
        if len(cand) == 0:
            break

        drop_row = cand.sample(1, random_state=SEED).iloc[0]

        donors_same = test[(test['aspect'] == a) &
                           (test['label'] == drop_row['label']) &
                           (~test['text_clean'].isin(gold['text_clean']))]
        if len(donors_same) > 0:
            donor = donors_same.sample(1, random_state=SEED).iloc[0]
            swap_type = 'SAME_EMOTION'
        else:
            donors_any = test[(test['aspect'] == a) &
                              (~test['text_clean'].isin(gold['text_clean']))]
            if len(donors_any) == 0:
                print(f"  ⚠️ Tidak ada donor untuk aspek {a} — swap dihentikan")
                break
            donor = donors_any.sample(1, random_state=SEED).iloc[0]
            swap_type = 'CROSS_EMOTION'
            swap_log.append(
                f"CROSS_EMOTION swap aspect={a}, "
                f"donor_emotion={donor['label']}, "
                f"drop_emotion={drop_row['label']}"
            )

        gold = gold.drop(gold[gold['text_clean'] == drop_row['text_clean']].index)
        gold = pd.concat([gold, donor.to_frame().T], ignore_index=True)
        gold = gold.drop_duplicates('text_clean').reset_index(drop=True)
        swaps += 1
        asp_vc = gold['aspect'].value_counts()

# ---------------------------------------------------------------------
# Simpan gold sample
# ---------------------------------------------------------------------
gold = gold.reset_index(drop=True)
gold.to_csv(OUTPUT_DIR / 'gold_sample_100.csv', index=False)

# ---------------------------------------------------------------------
# Verifikasi akhir
# ---------------------------------------------------------------------
asp_final = gold['aspect'].value_counts()
under_rep = [a for a in ASPECT_LIST if asp_final.get(a, 0) < 2]

print(f"\n=== Tahap B — Swap summary ===")
print(f"  Swaps dilakukan: {swaps} (maks {GOLD_MAX_SWAP})")
print(f"  Swap cross-emotion: {len(swap_log)}")

if under_rep:
    print(f"\n⚠️ FALLBACK §3.3.3: {under_rep} < 2. Analisis aspek pakai label lemah.")
    with open(RESULT_DIR / 'gold_sampling_fallback.json', 'w') as f:
        json.dump({
            'under_represented_aspects': under_rep,
            'swaps_done': swaps,
            'swap_log': swap_log,
            'quota_used': quota,
            'pool_sizes': pool_sizes,
        }, f, indent=2)
else:
    print(f"\n✅ Gold sampling OK (swaps={swaps})")

print(f"\n=== Gold final: n = {len(gold)} ===")
print("\nCross-tab emosi × aspek:")
print(pd.crosstab(gold['label'], gold['aspect']))

# ---------------------------------------------------------------------
# Simpan metadata kuota + random_state_notes untuk audit
# ---------------------------------------------------------------------
with open(RESULT_DIR / 'gold_sampling_meta.json', 'w') as f:
    json.dump({
        'N_target': GOLD_N,
        'N_final': len(gold),
        'weights': weights,
        'quota': quota,
        'pool_sizes': pool_sizes,
        'swaps_done': swaps,
        'swap_cross_emotion_count': len(swap_log),
        'under_represented_aspects': under_rep,
        'random_state_per_class': {e: SEED + i for i, e in enumerate(EMOSI_LIST)},
        'random_state_notes': {
            'sampling_per_class': 'SEED + i (uniquely seeded per emotion class)',
            'trim_and_swap':       'SEED (global)',
            'rationale': (
                'Sampling awal memakai seed unik per kelas (SEED + i) agar '
                'pemilihan baris antar kelas tidak berkorelasi. Tahap trim dan '
                'swap tetap memakai SEED global karena keduanya bersifat '
                'korektif, bukan sampling primer.'
            ),
        },
    }, f, indent=2)
print(f"\n✅ Metadata sampling: {RESULT_DIR / 'gold_sampling_meta.json'}")

