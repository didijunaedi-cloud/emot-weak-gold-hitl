import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from common import *
g,D=load_all()
# risk-coverage (rank by conf desc, cumulative error)
def rc(df,cc,pk,gc,covs):
    o=np.argsort(-df[cc].values,kind='stable'); e=(df[pk]!=df[gc]).values[o].astype(float)
    return {c:e[:int(round(c*len(e)))].mean() for c in covs}
covs=[.05,.10,.20,.30,.40,.50,1.0]
for tk,cc,pk,gc in [('emo','conf_emotion_avg','pred_emotion_ENSEMBLE','emotion_gold'),('asp','conf_aspect_avg','pred_aspect_ENSEMBLE','aspect_gold')]:
    R=pd.DataFrame({s:rc(D[s]['gm'],cc,pk,gc,covs) for s in SEEDS}); R['mean']=R.mean(axis=1); print(tk); print(R.round(3).to_string())
# confusion seed 42
gm=D[42]['gm']
for tk,pk,gc,labs in [('emotion','pred_emotion_ENSEMBLE','emotion_gold',EMO),('aspect','pred_aspect_ENSEMBLE','aspect_gold',ASP)]:
    cm=pd.crosstab(gm[gc],gm[pk]).reindex(index=labs,columns=labs,fill_value=0); print(tk); print(cm.to_string())
# distributions
te=D[42]['te']; print('test lexicon emo dist %'); print((te.label.value_counts(normalize=True)*100).round(2).to_string())
print('gold emo dist %'); print((gm.emotion_gold.value_counts(normalize=True)*100).round(1).to_string())
print('gold lexicon emo counts'); print(gm.label.value_counts().to_string())
print('gold asp gold'); print(gm.aspect_gold.value_counts().to_string())
print('train emo n',len(D[42]['train']),'val',len(D[42]['val']),'test',len(te),'total',len(D[42]['full']))
print('platform counts', D[42]['full'].platform.value_counts().to_dict())
print('gold in train/val:', gm.subset.value_counts().to_dict())
print('n_words p99 (words):',D[42]['full'].n_words.quantile(.99),'max',D[42]['full'].n_words.max())
