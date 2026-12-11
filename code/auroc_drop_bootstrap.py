"""Paired bootstrap (10,000 resamples, seed 2026) of the AUROC drop weak -> gold, mean over four seeds, same resampled gold indices for all seeds.
Manuscript values: emotion +0.121 [-0.036, 0.278]; aspect +0.251 [0.093, 0.395]."""
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *
g,D=load_all()
G={s:dict(ce=D[s]['gm'].conf_emotion_avg.values,ca=D[s]['gm'].conf_aspect_avg.values,we=(D[s]['gm'].pred_emotion_ENSEMBLE!=D[s]['gm'].label).values,ge=(D[s]['gm'].pred_emotion_ENSEMBLE!=D[s]['gm'].emotion_gold).values,wa=(D[s]['gm'].pred_aspect_ENSEMBLE!=D[s]['gm'].aspect).values,ga=(D[s]['gm'].pred_aspect_ENSEMBLE!=D[s]['gm'].aspect_gold).values) for s in SEEDS}
au=lambda y,c: roc_auc_score(y,-c)
print('point drop: emotion %.4f, aspect %.4f'%(np.mean([au(d['we'],d['ce'])-au(d['ge'],d['ce']) for d in G.values()]),np.mean([au(d['wa'],d['ca'])-au(d['ga'],d['ca']) for d in G.values()])))
rg=np.random.default_rng(2026); de=[];da=[]
for _ in range(10000):
    idx=rg.integers(0,100,100); e=[];a=[]
    for d in G.values():
        try: e.append(au(d['we'][idx],d['ce'][idx])-au(d['ge'][idx],d['ce'][idx])); a.append(au(d['wa'][idx],d['ca'][idx])-au(d['ga'][idx],d['ca'][idx]))
        except ValueError: pass   # resample with one outcome class only
    de.append(np.mean(e) if e else np.nan); da.append(np.mean(a) if a else np.nan)
print('95%% CI emotion %s aspect %s'%(np.nanpercentile(de,[2.5,97.5]).round(3),np.nanpercentile(da,[2.5,97.5]).round(3)))
