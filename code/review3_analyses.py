"""Review round 3 analyses (Tables S17-S21): CI of the four-seed gold macro-F1, kappa sensitivity to prevalence (needs annotator-level labels: set PRIVATE_GOLD=path/to/gold_consensus.csv; skipped otherwise), permutation tests stratified by gold emotion class, paired AUROC-drop bootstrap stratified by each task, joint-error counts per seed. QUICK=1 uses far fewer resamples (smoke test only)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, os, sys
from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score
from common import *
import common
Q=os.environ.get('QUICK')=='1'; PRIV=os.environ.get('PRIVATE_GOLD')
gfull=common._ids(pd.read_csv(PRIV)) if PRIV else None
g,D=load_all(); rng=np.random.default_rng(2026)
f1=lambda y,p:f1_score(y,p,average='macro',labels=sorted(set(y)|set(p)),zero_division=0)
auc=lambda y,s:np.nan if len(set(y))<2 else roc_auc_score(y,s)
G={s:D[s]['gm'].reset_index(drop=True) for s in SEEDS}
n=100
print('=== 1. CI of four-seed mean gold macro-F1 (resample gold indices, same indices for all seeds), B=2,000')
def boot_f1(stratcol,B=10000):
    out={'emotion':[], 'aspect':[]}
    base=G[42]
    strata={'emotion':base.emotion_gold.values,'aspect':base.aspect_gold.values}
    for task,gc,pc in (('emotion','emotion_gold','pred_emotion_ENSEMBLE'),('aspect','aspect_gold','pred_aspect_ENSEMBLE')):
        lab=strata[task] if stratcol else None
        for b in range(B):
            if stratcol:
                idx=np.concatenate([rng.choice(np.where(lab==c)[0],size=(lab==c).sum(),replace=True) for c in np.unique(lab)])
            else: idx=rng.integers(0,n,n)
            out[task].append(np.mean([f1(G[s][gc].values[idx],G[s][pc].values[idx]) for s in SEEDS]))
    return out
for strat in (False,True):
    o=boot_f1(strat,50 if Q else 2000)
    for t in o: print(f"  stratified={strat} {t}: mean of seeds {np.mean([f1(G[s][('emotion_gold' if t=='emotion' else 'aspect_gold')],G[s][('pred_emotion_ENSEMBLE' if t=='emotion' else 'pred_aspect_ENSEMBLE')]) for s in SEEDS]):.3f}; bootstrap 95% CI {np.percentile(o[t],[2.5,97.5]).round(3)}")
print('\n=== 2. Cohen kappa between experts: prevalence sensitivity (quota sample vs test-prevalence weights)')
if gfull is None: print('  skipped: set PRIVATE_GOLD to the annotator-level file'); gfull=pd.DataFrame()
gg=gfull.merge(G[42][['text_id','label','aspect']],on='text_id') if len(gfull) else gfull
if len(gfull):
    pt=D[42]['te']['label'].value_counts(normalize=True); pg=gg['label'].value_counts(normalize=True); w=gg['label'].map(pt/pg).values
    def wkappa(a,b,w):
        labs=sorted(set(a)|set(b)); K=len(labs); w=w/w.sum()
        po=np.sum(w*(a==b)); pa=np.array([np.sum(w*(a==c)) for c in labs]); pb=np.array([np.sum(w*(b==c)) for c in labs])
        pe=np.sum(pa*pb); return (po-pe)/(1-pe),po,pe,K
    for task,c1,c2 in (('emotion','emotion_expert_p1','emotion_expert_p2'),('aspect','aspect_expert_p1','aspect_expert_p2')):
        a=gg[c1].values; b=gg[c2].values; k=cohen_kappa_score(a,b); po=(a==b).mean(); K=len(set(a)|set(b))
        pabak=(K*po-1)/(K-1); kw,pow_,pew,_=wkappa(a,b,w)
        bs=[]
        for _ in range(50 if Q else 2000):
            i=rng.integers(0,n,n); bs.append(cohen_kappa_score(a[i],b[i]))
        # also kappa weighted to test prevalence, bootstrap
        bw=[]
        for _ in range(50 if Q else 2000):
            i=rng.integers(0,n,n); bw.append(wkappa(a[i],b[i],w[i])[0])
        print(f"  {task}: kappa {k:.3f} CI {np.percentile(bs,[2.5,97.5]).round(3)}; raw agreement {po:.2f}; PABAK {pabak:.3f}; test-prevalence-weighted kappa {kw:.3f} CI {np.nanpercentile(bw,[2.5,97.5]).round(3)} (weighted agreement {pow_:.2f}); K={K}")
        # per-class agreement for emotion
        if task=='emotion':
            for c in EMO:
                m=(a==c)|(b==c); print(f"     {EN[c]:<10} n_either {m.sum():3d} agree {((a==c)&(b==c)).sum():3d} ({((a==c)&(b==c)).sum()/max(m.sum(),1):.2f})")

print('\n=== 3. Stratified permutation sensitivity (strata = gold emotion class)')
sig=lambda gm:{'deadlock':gm.deadlock.astype(float).values,'lowconf':gm.lowconf.astype(float).values,'1-conf_emo':1-gm.conf_emotion_avg.values,'1-conf_asp':1-gm.conf_aspect_avg.values,'1-min':1-np.minimum(gm.conf_emotion_avg.values,gm.conf_aspect_avg.values),'1-mean':1-(gm.conf_emotion_avg.values+gm.conf_aspect_avg.values)/2}
for s in SEEDS:
    gm=G[s]; err=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).values
    x=(gm.route=='expert').values; lab=gm.emotion_gold.values; obs=err[x].mean(); B=200 if Q else 20000
    cnt={c:((lab==c)&x).sum() for c in np.unique(lab)}; idxs={c:np.where(lab==c)[0] for c in np.unique(lab)}
    null=np.empty(B)
    for b in range(B):
        sel=np.concatenate([rng.choice(idxs[c],size=cnt[c],replace=False) for c in idxs if cnt[c]>0]); null[b]=err[sel].mean()
    p_str=(1+(null>=obs).sum())/(B+1)
    # AUROC permutation within strata (error labels shuffled within gold emotion class)
    res={}
    for nm,sc in sig(gm).items():
        o=auc(err,sc); cn=[]
        for b in range(20 if Q else 1000):
            e2=err.copy()
            for c in idxs: e2[idxs[c]]=rng.permutation(err[idxs[c]])
            cn.append(auc(e2,sc))
        cn=np.array(cn); res[nm]=(o,(1+(np.abs(cn-0.5)>=abs(o-0.5)).sum())/1001)
    print(f"  seed {s}: stratified precision permutation p={p_str:.3f} (precision {obs:.3f}, null mean {null.mean():.3f}) | AUROC (stratified-permutation two-sided p): "+', '.join(f"{k} {v[0]:.3f} (p={v[1]:.3f})" for k,v in res.items()))
print('\n=== 4. Paired AUROC drop, bootstrap stratified by gold class of each task (four-seed mean, B=10,000)')
base=G[42]
for task,gcol,pcol,wcol,conf in (('emotion','emotion_gold','pred_emotion_ENSEMBLE','label','conf_emotion_avg'),('aspect','aspect_gold','pred_aspect_ENSEMBLE','aspect','conf_aspect_avg')):
    lab=base[gcol].values; idxs={c:np.where(lab==c)[0] for c in np.unique(lab)}; de=[]
    for b in range(50 if Q else 10000):
        i=np.concatenate([rng.choice(idxs[c],size=len(idxs[c]),replace=True) for c in idxs]); dd=[]
        for s in SEEDS:
            gm=G[s]; ew=(gm[pcol]!=gm[wcol]).values[i]; eg=(gm[pcol]!=gm[gcol]).values[i]; cf=gm[conf].values[i]
            a1=auc(ew,1-cf); a2=auc(eg,1-cf)
            if not(np.isnan(a1) or np.isnan(a2)): dd.append(a1-a2)
        if dd: de.append(np.mean(dd))
    print(f"  {task}: mean delta {np.mean(de):.3f} 95% CI {np.percentile(de,[2.5,97.5]).round(3)}")
print('\n=== 5. Error rates per seed')
for s in SEEDS:
    gm=G[s]; ee=gm.pred_emotion_ENSEMBLE!=gm.emotion_gold; ea=gm.pred_aspect_ENSEMBLE!=gm.aspect_gold
    print(f"  seed {s}: emotion error {ee.mean():.3f} aspect error {ea.mean():.3f} joint error {(ee|ea).mean():.3f} (n joint wrong {(ee|ea).sum()}, joint correct {(~(ee|ea)).sum()})")
print('  mean joint error', np.mean([((G[s].pred_emotion_ENSEMBLE!=G[s].emotion_gold)|(G[s].pred_aspect_ENSEMBLE!=G[s].aspect_gold)).mean() for s in SEEDS]).round(4))
