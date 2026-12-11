"""Permutation p-value of the gold-trained logistic router (5-fold CV AUROC) for every seed; 1,000 permutations, RNG 0."""
import numpy as np, warnings, sys
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import *
g,D=load_all(); mk=lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
import sys
SEL=[int(x) for x in sys.argv[1:]] or [42,27,13,55]
for s in SEL:
    gm=D[s]['gm']; ce,ca=gm.conf_emotion_avg,gm.conf_aspect_avg
    X=np.column_stack([gm.deadlock.astype(int),gm.lowconf.astype(int),1-ce,1-ca,1-np.minimum(ce,ca),gm.n_words]).astype(float)
    y=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).astype(int).values
    cv=StratifiedKFold(5,shuffle=True,random_state=s)
    obs=roc_auc_score(y,cross_val_predict(mk(),X,y,cv=cv,method='predict_proba')[:,1]); rng=np.random.default_rng(0); c=0
    for _ in range(1000):
        yp=rng.permutation(y); c+= roc_auc_score(yp,cross_val_predict(mk(),X,yp,cv=cv,method='predict_proba')[:,1])>=obs
    print(f"seed {s}: observed {obs:.3f}, permutation p = {(c+1)/1001:.3f}",flush=True)
