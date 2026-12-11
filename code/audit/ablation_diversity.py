import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, confusion_matrix
from collections import Counter
from common import *
g,D=load_all(); sd=lambda x:np.std(x,ddof=1)
f1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
# ablation seed 42 on test
te=D[42]['te']; N=len(te)
dl=te.deadlock.astype(bool); lc=te.lowconf.astype(bool)
print('deadlock n',dl.sum(),dl.mean(),'lowconf n',lc.sum(),lc.mean(),'overlap',(dl&lc).sum(),'lc only',(lc&~dl).sum(),'union',(dl|lc).sum(),(dl|lc).mean())
def comb_f1(df,ep,ap,er='label',ar='aspect'): return (f1(df[er],df[ep])+f1(df[ar],df[ap]))/2
print('ensemble combined F1',comb_f1(te,'pred_emotion_ENSEMBLE','pred_aspect_ENSEMBLE'),'emo',f1(te.label,te.pred_emotion_ENSEMBLE),'asp',f1(te.aspect,te.pred_aspect_ENSEMBLE))
print('IndoBERT combined',comb_f1(te,'pred_emotion_INDOBERT','pred_aspect_INDOBERT'),'emo',f1(te.label,te.pred_emotion_INDOBERT),'asp',f1(te.aspect,te.pred_aspect_INDOBERT))
for m in MODELS: print(m,round(comb_f1(te,f'pred_emotion_{m}',f'pred_aspect_{m}'),4))
# single + confidence HER: needs primary threshold p5 of val on INDOBERT conf
va=D[42]['val']
te_,ta_=va.conf_emotion_INDOBERT.quantile(.05),va.conf_aspect_INDOBERT.quantile(.05)
her_single=((te.conf_emotion_INDOBERT<te_)|(te.conf_aspect_INDOBERT<ta_)).mean(); print('single+conf HER',her_single)
# thresholds ensemble
print('thr emo/asp from val avg conf p5: %.3f %.3f'%(va.conf_emotion_avg.quantile(.05),va.conf_aspect_avg.quantile(.05)))
# w/o ensemble 2 judges: INDOBERT+INDOROBERTA? skip
# diversity
for tk,col in (('emotion','label'),('aspect','aspect')):
    K=[];Q=[];Dr=[]
    for s in SEEDS:
        t=D[s]['te']
        for a,b in [('INDOBERT','INDOROBERTA'),('INDOBERT','DISTILBERT'),('INDOROBERTA','DISTILBERT')]:
            pa,pb=t[f'pred_{tk}_{a}'].values,t[f'pred_{tk}_{b}'].values; y=t[col].values
            K.append(cohen_kappa_score(pa,pb)); Dr.append((pa!=pb).mean()*100)
            ca=(pa==y);cb=(pb==y); n11=(ca&cb).sum();n00=(~ca&~cb).sum();n10=(ca&~cb).sum();n01=(~ca&cb).sum()
            Q.append((n11*n00-n01*n10)/(n11*n00+n01*n10))
    print(tk,'kappa %.3f±%.3f [%.3f-%.3f]  Q %.3f±%.3f [%.3f-%.3f]  disagree %.1f±%.1f'%(np.mean(K),sd(K),min(K),max(K),np.mean(Q),sd(Q),min(Q),max(Q),np.mean(Dr),sd(Dr)))
    Dseed=[np.mean([ (D[s]['te'][f'pred_{tk}_{a}']!=D[s]['te'][f'pred_{tk}_{b}']).mean()*100 for a,b in [('INDOBERT','INDOROBERTA'),('INDOBERT','DISTILBERT'),('INDOROBERTA','DISTILBERT')]]) for s in SEEDS]
    print('  disagreement SD across 4 seed means %.2f'%sd(Dseed))
