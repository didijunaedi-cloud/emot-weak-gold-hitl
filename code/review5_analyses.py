"""Review round 5 (public data only). (1) Reliability of ensemble confidence: equal-count bins, Brier decomposition, against weak labels (test set) and against gold; (2) per-class precision/recall/F1 of the ensemble on gold; (3) ensemble-lexicon agreement on test vs gold. Writes review5_*.csv, fig_reliability_equalcount.pdf."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from common import *
g,D=load_all(); T={'emotion':('conf_emotion_avg','pred_emotion_ENSEMBLE','emotion_gold','label',EMO),'aspect':('conf_aspect_avg','pred_aspect_ENSEMBLE','aspect_gold','aspect',ASP)}
def decomp(c,y,k=10):
    bins=np.array_split(np.argsort(c),k); base=y.mean(); n=len(c)
    rel=sum(len(b)/n*(c[b].mean()-y[b].mean())**2 for b in bins); res=sum(len(b)/n*(y[b].mean()-base)**2 for b in bins)
    return dict(mean_conf=c.mean(),accuracy=base,gap=c.mean()-base,ece_equalcount=sum(len(b)/n*abs(c[b].mean()-y[b].mean()) for b in bins),brier=np.mean((c-y)**2),reliability=rel,resolution=res,uncertainty=base*(1-base)),[(c[b].mean(),y[b].mean(),len(b)) for b in bins]
rows=[];curves={}
for task,(cc,pc,gc,lc,cl) in T.items():
    for ref in ('weak (test, n=761)','gold (n=100)'):
        R=[]
        for s in SEEDS:
            if ref.startswith('weak'): d=D[s]['te']; y=(d[pc]==d[lc]).values.astype(float)
            else: d=D[s]['gm']; y=(d[pc]==d[gc]).values.astype(float)
            m,cv=decomp(d[cc].values,y); R.append(m)
            if s==42: curves[(task,ref)]=cv
        r=pd.DataFrame(R).mean().to_dict(); r.update(task=task,reference=ref); rows.append(r)
A=pd.DataFrame(rows)[['task','reference','mean_conf','accuracy','gap','ece_equalcount','brier','reliability','resolution','uncertainty']]; print('1. Reliability / Brier (4-seed mean, 10 equal-count bins)'); print(A.round(3).to_string(index=False)); A.round(4).to_csv(os.path.join(OUT_DIR,'review5_reliability_brier.csv'),index=False)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.4))
for a,task in zip(ax,T):
    for ref,mk,col in (('weak (test, n=761)','o','tab:blue'),('gold (n=100)','s','tab:orange')):
        cv=np.array(curves[(task,ref)]); a.plot(cv[:,0],cv[:,1],marker=mk,color=col,label=ref,lw=1)
    a.plot([0,1],[0,1],'k:',lw=.8); a.set_xlim(0,1.02); a.set_ylim(0,1.02); a.set_xlabel('Mean confidence (10 equal-count bins)'); a.set_ylabel('Accuracy'); a.set_title(task.capitalize()+' (seed 42)',fontsize=9); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'fig_reliability_equalcount.pdf')); fig.savefig(os.path.join(OUT_DIR,'fig_reliability_equalcount.png'),dpi=200)
# 2. per-class gold
out=[]
for task,(cc,pc,gc,lc,cl) in T.items():
    P=[]
    for s in SEEDS:
        d=D[s]['gm']; p,r,f,n=precision_recall_fscore_support(d[gc],d[pc],labels=cl,zero_division=0); P.append(np.c_[p,r,f])
    P=np.mean(P,0); d=D[42]['gm']; sup=d[gc].value_counts().reindex(cl).fillna(0).astype(int).values; npred=d[pc].value_counts().reindex(cl).fillna(0).astype(int).values
    for i,c in enumerate(cl): out.append(dict(task=task,cls=EN[c],gold_n=sup[i],predicted_n_seed42=npred[i],precision=P[i,0],recall=P[i,1],f1=P[i,2]))
B=pd.DataFrame(out); print('2. Per-class gold (precision/recall/F1 = 4-seed mean; counts seed 42)'); print(B.round(3).to_string(index=False)); B.round(4).to_csv(os.path.join(OUT_DIR,'review5_perclass_gold.csv'),index=False)
# 3. ensemble-lexicon agreement
out=[]
for task,(cc,pc,gc,lc,cl) in T.items():
    t=np.mean([(D[s]['te'][pc]==D[s]['te'][lc]).mean() for s in SEEDS]); gl=np.mean([(D[s]['gm'][pc]==D[s]['gm'][lc]).mean() for s in SEEDS]); gg=np.mean([(D[s]['gm'][pc]==D[s]['gm'][gc]).mean() for s in SEEDS]); gw=np.mean([(D[s]['gm'][lc]==D[s]['gm'][gc]).mean() for s in SEEDS])
    out.append(dict(task=task,test_ensemble_vs_lexicon=t,gold_ensemble_vs_lexicon=gl,gold_ensemble_vs_gold=gg,gold_lexicon_vs_gold=gw))
C=pd.DataFrame(out); print('3. Agreement'); print(C.round(3).to_string(index=False)); C.round(4).to_csv(os.path.join(OUT_DIR,'review5_agreement.csv'),index=False)
