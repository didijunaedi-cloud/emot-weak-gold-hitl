"""Review round 2 (point 2c): can annotator noise alone explain the low gold AUROC?
Simulation. For each seed we keep the observed ensemble predictions and confidences of the 100 gold comments, and assume the confidence signal is as informative
about the TRUE error as it is about the weak-label error (target AUROC 0.825 emotion / 0.836 aspect). True labels are generated from the predictions, the reference
label is then corrupted with annotator noise matched to the observed raw agreement of the two experts (emotion 0.39, aspect 0.48), and the AUROC against the
corrupted reference is recomputed. Assumptions: symmetric uniform noise over the other classes; reference = one annotator's label (the adjudicated label may be less noisy)."""
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import rankdata
from common import *
rng=np.random.default_rng(2026); NS=1000
g,D=load_all()
def auc_fast(y,s):
    n1=y.sum(); n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    r=rankdata(s); return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def noise_a(po,K): return brentq(lambda a:a*a+(1-a)**2/(K-1)-po,1/K,1.0)
def run(conf,K,target,true_acc,po,sd_noise=None):
    c=np.clip(conf,1e-6,1-1e-6); z=np.log(c/(1-c)); z=(z-z.mean())/z.std()
    def q(c0,c1): return 1/(1+np.exp(-(c0+c1*z)))      # P(true prediction correct)
    def fit(c1): return brentq(lambda c0:q(c0,c1).mean()-true_acc,-12,12)
    def mean_auc(c1):
        c0=fit(c1); p=q(c0,c1); a=[]
        for _ in range(200):
            ok=rng.random(len(p))<p; a.append(auc_fast((~ok).astype(int),-z))
        return np.nanmean(a)-target
    c1=brentq(mean_auc,0.01,6); c0=fit(c1); p=q(c0,c1); a=noise_a(po,K)
    out=[];clean=[];sub=[];nsub=[]
    for _ in range(NS):
        ok=rng.random(len(p))<p
        # reference label equals the prediction when (truth=prediction and no noise) or by chance when noisy
        ann_right=rng.random(len(p))<a
        # noisy reference agrees with the prediction if (truth==pred and annotator right) or (truth!=pred and annotator wrong and lands on pred: prob 1/(K-1))
        agree=np.where(ok,ann_right,(~ann_right)&(rng.random(len(p))<1/(K-1)))
        out.append(auc_fast((~agree).astype(int),-z)); clean.append(auc_fast((~ok).astype(int),-z))
        # two independent annotators; keep comments on which they agree (reference = agreed label)
        r1=rng.random(len(p))<a; r2=rng.random(len(p))<a
        both=r1&r2; same_wrong=(~r1)&(~r2)&(rng.random(len(p))<1/(K-1))
        keep=both|same_wrong; ref_true=both
        # agreed label equals truth if both right; the prediction agrees with it if (ok & both) or (~ok & same_wrong & lands on pred) -> approximate: ~ok & same_wrong & 1/(K-1)... use prob 1/(K-1)
        agree2=np.where(ok,both,same_wrong&(rng.random(len(p))<1/(K-1)))
        if keep.sum()>=10: sub.append(auc_fast((~agree2[keep]).astype(int),-z[keep])); nsub.append(keep.sum())
    return np.nanmean(clean),np.nanmean(out),np.nanpercentile(out,[2.5,97.5]),a,np.nanstd(out),np.nanmean(sub),np.nanpercentile(sub,[2.5,97.5]),np.mean(nsub)
rows=[]
for task,K,target,po,obs,cols in (('emotion',7,0.825,0.39,0.545,'conf_emotion_avg'),('aspect',5,0.836,0.48,0.567,'conf_aspect_avg')):
    for acc in ((0.84,0.60) if task=='emotion' else (0.885,0.70)):
        res=[run(D[s]['gm'][cols].values,K,target,acc,po) for s in SEEDS]
        rows.append(dict(task=task,assumed_true_acc=acc,noise_a=np.mean([r[3] for r in res]),auroc_true_ref=np.mean([r[0] for r in res]),auroc_noisy_ref=np.mean([r[1] for r in res]),
            lo=np.mean([r[2][0] for r in res]),hi=np.mean([r[2][1] for r in res]),observed_gold=obs,
            auroc_agreed_subset=np.mean([r[5] for r in res]),sub_lo=np.mean([r[6][0] for r in res]),sub_hi=np.mean([r[6][1] for r in res]),n_agreed=np.mean([r[7] for r in res]),observed_agreed=0.583 if task=='emotion' else 0.574))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.round(4).to_csv(os.path.join(OUT_DIR,'review2_attenuation_simulation.csv'),index=False)
