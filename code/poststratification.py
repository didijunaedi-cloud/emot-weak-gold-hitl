"""Post-stratify the gold sample to the test-set distribution of lexicon labels (emotion strata or aspect strata); four-seed mean of error rates."""
import numpy as np, pandas as pd
from common import *
g,D=load_all(); te=D[42]['te']; rows=[]
for strat,col in (('emotion strata (7)','label'),('aspect strata (5)','aspect')):
    pt=te[col].value_counts(normalize=True)
    for s in SEEDS:
        gm=D[s]['gm']; pg=gm[col].value_counts(normalize=True); w=gm[col].map(pt/pg).values
        ee=(gm.pred_emotion_ENSEMBLE!=gm.emotion_gold).values; ea=(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold).values; ej=ee|ea
        rows.append(dict(strat=strat,seed=s,emo=np.average(ee,weights=w),asp=np.average(ea,weights=w),joint=np.average(ej,weights=w),eff_n=w.sum()**2/(w**2).sum(),unw_emo=ee.mean(),unw_asp=ea.mean(),unw_joint=ej.mean()))
R=pd.DataFrame(rows); print(R.round(3).to_string()); M=R.groupby('strat').mean(numeric_only=True).drop(columns='seed'); print(M.round(3).to_string()); M.round(4).to_csv(os.path.join(OUT_DIR,'poststrat.csv'))
R.round(4).to_csv(os.path.join(OUT_DIR,'poststrat_perseed.csv'),index=False)
