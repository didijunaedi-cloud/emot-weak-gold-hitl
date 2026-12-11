"""Review round 4 (public data only): (1) cross-seed bootstrap interval for the post-stratified routing metrics (four-seed mean; same resampled gold indices for all seeds; weights recomputed in each resample);
(2) attenuation simulation re-run with higher annotator noise (agreement weighted to test-set prevalence: emotion 0.34, aspect 0.32). QUICK=1 = smoke test."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import *
Q=os.environ.get('QUICK')=='1'; B=200 if Q else 5000
rng=np.random.default_rng(2026); g,D=load_all()
te=D[42]['te']; pt=te['label'].value_counts(normalize=True)
def auc(y,sc,w):
    y=np.asarray(y).astype(int); return np.nan if y.min()==y.max() else roc_auc_score(y,sc,sample_weight=w)
G={}
for s in SEEDS:
    gm=D[s]['gm'].reset_index(drop=True).copy()
    gm['ee']=gm.pred_emotion_ENSEMBLE!=gm.emotion_gold; gm['ea']=gm.pred_aspect_ENSEMBLE!=gm.aspect_gold; gm['ej']=gm.ee|gm.ea; gm['rb']=gm.route!='auto'; G[s]=gm
def metrics(gm,w):
    her=np.average(gm.rb,weights=w); err=np.average(gm.ej,weights=w); prec=np.sum(w*gm.rb*gm.ej)/np.sum(w*gm.rb) if gm.rb.any() else np.nan
    return [her,prec,prec/err,auc(gm.ee,1-gm.conf_emotion_avg,w),auc(gm.ea,1-gm.conf_aspect_avg,w)]
names=['HER','routing precision','lift','AUROC emotion','AUROC aspect']
def wts(gm):
    pg=gm['label'].value_counts(normalize=True); w=gm['label'].map(pt/pg).values; return w/w.mean()
pt_est=np.mean([metrics(G[s],wts(G[s])) for s in SEEDS],axis=0)
bs=[]
for _ in range(B):
    i=rng.integers(0,100,100); m=[]
    for s in SEEDS:
        gm=G[s].iloc[i]; m.append(metrics(gm,wts(gm)))
    bs.append(np.nanmean(m,axis=0))
bs=np.array(bs); lo,hi=np.nanpercentile(bs,[2.5,97.5],axis=0)
R=pd.DataFrame(dict(metric=names,four_seed_mean=pt_est,lo=lo,hi=hi)); print(f'1. Post-stratified four-seed mean, cross-seed bootstrap 95pct CI (B={B})'); print(R.round(3).to_string(index=False))
R.round(4).to_csv(os.path.join(OUT_DIR,'review4_poststrat_crossseed_ci.csv'),index=False)
# 2. attenuation with higher noise
src=open(os.path.join(HERE,'attenuation_simulation.py')).read().split('rows=[]')[0]
src=src.replace('NS=1000','NS=%d'%(100 if Q else 1000)); exec(src)
rows=[]
for task,K,target,po,obs,cols,acc in (('emotion',7,0.825,0.34,0.545,'conf_emotion_avg',0.84),('emotion',7,0.825,0.34,0.545,'conf_emotion_avg',0.60),('aspect',5,0.836,0.32,0.567,'conf_aspect_avg',0.885),('aspect',5,0.836,0.32,0.567,'conf_aspect_avg',0.70)):
    res=[run(G[s][cols].values,K,target,acc,po) for s in SEEDS]
    rows.append(dict(task=task,assumed_true_acc=acc,agreement_used=po,noise_a=np.mean([r[3] for r in res]),auroc_true_ref=np.mean([r[0] for r in res]),auroc_noisy_ref=np.mean([r[1] for r in res]),lo=np.mean([r[2][0] for r in res]),hi=np.mean([r[2][1] for r in res]),observed_gold=obs))
A=pd.DataFrame(rows); print('2. Attenuation, higher noise'); print(A.round(3).to_string(index=False)); A.round(4).to_csv(os.path.join(OUT_DIR,'review4_attenuation_high_noise.csv'),index=False)
