import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
from common import *
g,D=load_all(); sd=lambda x:np.std(x,ddof=1)
def jerr(df,ref):
    if ref=='weak': return ((df.pred_emotion_ENSEMBLE!=df.label)|(df.pred_aspect_ENSEMBLE!=df.aspect)).astype(int)
    return ((df.pred_emotion_ENSEMBLE!=df.emotion_gold)|(df.pred_aspect_ENSEMBLE!=df.aspect_gold)).astype(int)
def sig(df):
    ce,ca=df.conf_emotion_avg,df.conf_aspect_avg
    return {'deadlock':df.deadlock.astype(int),'lowconf':df.lowconf.astype(int),'1-conf_emo':1-ce,'1-conf_asp':1-ca,'1-min':1-np.minimum(ce,ca),'1-mean':1-(ce+ca)/2}
res={}
for s in SEEDS:
    te=D[s]['te']; gm=D[s]['gm']; st=sig(te); sg=sig(gm)
    for k in st:
        res.setdefault(k,{'w':[],'g':[]})
        res[k]['w'].append(roc_auc_score(jerr(te,'weak'),st[k])); res[k]['g'].append(roc_auc_score(jerr(gm,'gold'),sg[k]))
print('Table5 combined: signal weak gold')
for k,v in res.items(): print(f"{k:11s} weak {np.mean(v['w']):.3f}±{sd(v['w']):.3f}  gold {np.mean(v['g']):.3f}±{sd(v['g']):.3f}  delta {np.mean(v['w'])-np.mean(v['g']):+.3f}")
# per task gold aggregate signals
for tk,pk,gc in [('emo','pred_emotion_ENSEMBLE','emotion_gold'),('asp','pred_aspect_ENSEMBLE','aspect_gold')]:
    for nm in ['1-min','1-mean']:
        a=[]
        for s in SEEDS:
            gm=D[s]['gm']; a.append(roc_auc_score((gm[pk]!=gm[gc]).astype(int),sig(gm)[nm]))
        print(tk,nm,'%.3f±%.3f'%(np.mean(a),sd(a)))
# seed42 gold per-signal
print('seed42 gold:',{k:round(roc_auc_score(jerr(D[42]['gm'],'gold'),v),3) for k,v in sig(D[42]['gm']).items()})
# Table 6: precision at volumes (weak, test): top-k% by signal vs error
print('Table6')
for vol in [10,25,41,60]:
    dl=[];tc=[]
    for s in SEEDS:
        te=D[s]['te']; e=jerr(te,'weak').values; n=int(round(len(te)*vol/100))
        # deadlock: samples with deadlock; rank ties? take all deadlock if k>=; else random? use deadlock score then 1-mean as tiebreak
        sc=te.deadlock.astype(float).values + 1e-6*(1-te.conf_emotion_avg.values)  # tie-break by low conf
        idx=np.argsort(-sc)[:n]; dl.append(e[idx].mean()*100)
        cc=1-np.minimum(te.conf_emotion_avg,te.conf_aspect_avg).values; idx=np.argsort(-cc)[:n]; tc.append(e[idx].mean()*100)
    print(vol,'deadlock %.1f±%.1f top-conf(1-min) %.1f±%.1f delta %+.1f sd %.1f'%(np.mean(dl),sd(dl),np.mean(tc),sd(tc),np.mean(dl)-np.mean(tc),sd(np.array(dl)-np.array(tc))))
# Mann-Whitney seed42
for nm,df in (('test',D[42]['te']),('gold',D[42]['gm'])):
    x=df.route=='expert'; c=df.conf_emotion_avg; u=mannwhitneyu(c[~x],c[x],method='asymptotic')
    print(nm,'medians A %.3f B %.3f n %d %d p %.2e rb %.3f'%(c[~x].median(),c[x].median(),(~x).sum(),x.sum(),u.pvalue,1-2*u.statistic/((~x).sum()*x.sum())))
