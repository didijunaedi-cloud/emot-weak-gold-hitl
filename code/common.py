"""Shared loaders. Default DATA_DIR = ../data (public, text-free release). Also works with the private files (it then derives text_id / n_words)."""
import os, glob, hashlib
import pandas as pd, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
DATA_DIR=os.environ.get('DATA_DIR',os.path.join(HERE,'..','data'))
OUT_DIR=os.environ.get('OUT_DIR',os.path.join(HERE,'..','results')); os.makedirs(OUT_DIR,exist_ok=True)
SEEDS=[42,13,27,55]
EN={'MARAH':'Angry','SEDIH':'Sad','TAKUT':'Fear','SENANG':'Happy','CINTA':'Love','TERKEJUT':'Surprised','NETRAL':'Neutral',
    'PERFORMA_BATERAI':'Battery Performance','KEMUDAHAN_CHARGING':'Charging Ease','HARGA_SUBSIDI':'Subsidy Price','INFRASTRUKTUR':'Infrastructure','AFTERSALES':'Aftersales'}
EMO=['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']; ASP=['PERFORMA_BATERAI','KEMUDAHAN_CHARGING','HARGA_SUBSIDI','INFRASTRUKTUR','AFTERSALES']
MODELS=['INDOBERT','INDOROBERTA','DISTILBERT']
def _first(patterns):
    for p in patterns:
        m=sorted(x for x in glob.glob(os.path.join(DATA_DIR,'*'+p+'*.csv')))
        if m: return m[0]
    raise FileNotFoundError(patterns)
def _ids(d):
    if 'text_id' not in d: d['text_id']=d.text_clean.map(lambda s:hashlib.sha1(s.encode('utf8')).hexdigest()[:12])
    if 'n_words' not in d and 'text_clean' in d: d['n_words']=d.text_clean.str.split().str.len()
    return d
def load_gold_full(): return _ids(pd.read_csv(_first(['gold_labels','gold_consensus'])))
def load_gold(): return load_gold_full()[['text_id','emotion_gold','aspect_gold']]
def load_seed(s):
    cand=[x for x in glob.glob(os.path.join(DATA_DIR,'*.csv')) if f'seed{s}' in os.path.basename(x) and ('predictions' in x or 'data_with_confidence' in x)]
    return _ids(pd.read_csv(sorted(cand)[0]))
def load_all():
    g=load_gold(); D={}
    for s in SEEDS:
        d=load_seed(s); D[s]=dict(full=d,train=d[d.subset=='train'],val=d[d.subset=='val'],te=d[d.subset=='test'],gm=g.merge(d,on='text_id'))
    return g,D
