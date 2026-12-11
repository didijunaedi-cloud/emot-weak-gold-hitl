"""Re-run the notebook's ordered keyword cascade for Table 7 (needs the private gold texts: PRIVATE_GOLD=gold_consensus.csv)."""
import os,sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import pandas as pd
from common import *
P=os.environ['PRIVATE_GOLD']; pg=pd.read_csv(P)[['text_clean']]; pg=_ids(pg) if False else pg
import hashlib
pg['text_id']=pg.text_clean.map(lambda s:hashlib.sha1(s.encode()).hexdigest()[:12])
g,D=load_all(); gm=D[42]['gm'].merge(pg,on='text_id')
gm['salah']=(gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold); s=gm[gm.salah].copy()
def kategori(t):
    t=str(t).lower()
    if any(w in t for w in ['wkwk','haha','hahaha','cakep','keren','bagus','mantap']) and any(w in t for w in ['gak','nggak','tidak','bukan','jangan','susah','sulit','mahal']): return 'Sarcasm'
    if any(w in t for w in ['gak','nggak','tidak','bukan','jangan']): return 'Negation cue'
    if any(w in t for w in ['soh','soc','bms','kwh','spklu','bldc','cc']): return 'Technical code-mixing'
    if len(t)<40: return 'Short text (<40 characters)'
    return 'Other'
s['cat']=s.text_clean.map(kategori); print(len(s)); print(s.cat.value_counts())
for c,g in s.groupby('cat'):
    print('==',c,len(g))
    for _,r in g.sort_values('text_clean',key=lambda x:x.str.len()).head(4).iterrows(): print('  ',r.text_clean[:110],'|',r.emotion_gold,'->',r.pred_emotion_ENSEMBLE,'|',r.aspect_gold,'->',r.pred_aspect_ENSEMBLE)
