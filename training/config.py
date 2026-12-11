# Config / ontology / hyper-parameters (verbatim from notebook).


# ======================================================================
# [original notebook cell index 4]
# ======================================================================
# ---------------------------------------------------------------------
# CELL 02 — Config & Ontologi
# ---------------------------------------------------------------------
EMOSI_LIST  = ['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']
ASPECT_LIST = ['PERFORMA_BATERAI','KEMUDAHAN_CHARGING','HARGA_SUBSIDI',
               'INFRASTRUKTUR','AFTERSALES']

MODEL_CONFIGS = {
    'INDOBERT':   'indobenchmark/indobert-base-p1',
    'INDOROBERTA':'cahya/roberta-base-indonesian-522M',
    'DISTILBERT': 'distilbert-base-multilingual-cased',
}
HYPER = dict(lr=2e-5, wd=0.01, batch=16, max_len=128,
             max_epochs=12, patience=3, min_delta=1e-3, warmup_ratio=0.1)
SEEDS_MULTI = [42, 13, 27, 55]
SEED_MAIN   = 42

LEV_THRESH      = 0.85
MIN_CHAR        = 10
MIN_WORDS       = 3
GOLD_N          = 100
GOLD_MAX_SWAP   = 5
KAPPA_THRESHOLD = 0.67
BOOTSTRAP_N     = 1000

config = dict(EMOSI_LIST=EMOSI_LIST, ASPECT_LIST=ASPECT_LIST,
              HYPER=HYPER, SEEDS_MULTI=SEEDS_MULTI, SEED_MAIN=SEED_MAIN,
              LEV_THRESH=LEV_THRESH, GOLD_N=GOLD_N)
cfg_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()
with open(OUTPUT_DIR / 'config_hash.json','w') as f:
    json.dump({'config': config, 'hash': cfg_hash}, f, indent=2)
print("Config hash:", cfg_hash)
