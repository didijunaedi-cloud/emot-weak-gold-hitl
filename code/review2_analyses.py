"""Sensitivity analyses requested in review round 2 (quota sampling, low kappa, CJT proxies, ablation across seeds).
Public-data analyses use data/gold_labels.csv (emo_agree, asp_agree) + predictions_seed*.csv.
The 'either annotator' reference needs annotator-level labels (not released): set PRIVATE_GOLD=path/to/gold_consensus.csv to run it."""
import os, itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import *
rng=np.random.default_rng(2026); B=2000
g,D=load_all(); gf=load_gold_full()[['text_id','emo_agree','asp_agree']]
def auc(y,sc,w=None):
    y=np.asarray(y).astype(int)
    return np.nan if y.min()==y.max() else roc_auc_score(y,sc,sample_weight=w)
def prep(gm):
    gm=gm.merge(gf,on='text_id'); gm['ee']=(gm.pred_emotion_ENSEMBLE!=gm.emotion_gold); gm['ea']=(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)
    gm['ej']=gm.ee|gm.ea; gm['route_b']=(gm.route!='auto'); return gm
te=D[42]['te']; pt=te['label'].value_counts(normalize=True)
out=[]
# 1. post-stratified routing metrics (weights = test prevalence of lexicon emotion class / gold prevalence)
def routing(gm,w):
    her=np.average(gm.route_b,weights=w); err=np.average(gm.ej,weights=w)
    prec=np.sum(w*gm.route_b*gm.ej)/np.sum(w*gm.route_b); rec=np.sum(w*gm.route_b*gm.ej)/np.sum(w*gm.ej)
    return dict(HER=her,prec=prec,rec=rec,base_err=err,lift=prec/err,
        auc_emo=auc(gm.ee,1-gm.conf_emotion_avg,w),auc_asp=auc(gm.ea,1-gm.conf_aspect_avg,w))
rows=[]
for s in SEEDS:
    gm=prep(D[s]['gm']); pg=gm['label'].value_counts(normalize=True); w=gm['label'].map(pt/pg).values; w=w/w.mean()
    r0=routing(gm,np.ones(len(gm))); r1=routing(gm,w); neff=w.sum()**2/(w**2).sum()
    # bootstrap CI for weighted metrics (resample gold indices, keep class weights)
    bs=[]
    for _ in range(B):
        i=rng.integers(0,len(gm),len(gm)); bs.append(routing(gm.iloc[i],w[i]))
    bs=pd.DataFrame(bs)
    rows.append(dict(seed=s,neff=neff,**{f'unw_{k}':v for k,v in r0.items()},**{f'ps_{k}':v for k,v in r1.items()},
        **{f'lo_{k}':bs[k].quantile(.025) for k in r1},**{f'hi_{k}':bs[k].quantile(.975) for k in r1}))
R=pd.DataFrame(rows); R.round(4).to_csv(os.path.join(OUT_DIR,'review2_poststrat_routing_perseed.csv'),index=False)
print('POST-STRATIFIED (emotion lexicon strata)'); print(R.drop(columns='seed').agg(['mean','std']).T.round(3).to_string())
# 2. agreement subsets
rows=[]
for s in SEEDS:
    gm=prep(D[s]['gm']); r={}
    for name,m,cols in (('emo_agree',gm.emo_agree,'e'),('asp_agree',gm.asp_agree,'a'),('both_agree',gm.emo_agree&gm.asp_agree,'b')):
        x=gm[m]; r[f'{name}_n']=len(x)
        if cols in 'eb': r[f'{name}_auc_emo']=auc(x.ee,1-x.conf_emotion_avg); r[f'{name}_acc_emo']=1-x.ee.mean()
        if cols in 'ab': r[f'{name}_auc_asp']=auc(x.ea,1-x.conf_aspect_avg); r[f'{name}_acc_asp']=1-x.ea.mean()
    rows.append(r)
A=pd.DataFrame(rows); print('AGREEMENT SUBSETS (mean, sd over seeds)'); print(A.agg(['mean','std']).T.round(3).to_string())
A.round(4).to_csv(os.path.join(OUT_DIR,'review2_agreement_subsets.csv'),index=False)
gm42=prep(D[42]['gm'])
for name,m,col,sc in (('emo_agree',gm42.emo_agree,'ee','conf_emotion_avg'),('asp_agree',gm42.asp_agree,'ea','conf_aspect_avg')):
    x=gm42[m].reset_index(drop=True); bs=[auc(x[col].values[i],1-x[sc].values[i]) for i in (rng.integers(0,len(x),len(x)) for _ in range(B))]
    print(name,'seed42 AUROC CI',np.nanpercentile(bs,[2.5,97.5]).round(3),'n',len(x),'errors',int(x[col].sum()))
# 3. either-annotator reference (private)
P=os.environ.get('PRIVATE_GOLD')
if P and os.path.exists(P):
    pg=pd.read_csv(P); pg['text_id']=pg.text_clean.map(lambda s:__import__('hashlib').sha1(s.encode()).hexdigest()[:12])
    rows=[]
    for s in SEEDS:
        gm=prep(D[s]['gm']).merge(pg[['text_id','emotion_expert_p1','emotion_expert_p2','aspect_expert_p1','aspect_expert_p2']],on='text_id')
        ee=~((gm.pred_emotion_ENSEMBLE==gm.emotion_expert_p1)|(gm.pred_emotion_ENSEMBLE==gm.emotion_expert_p2))
        ea=~((gm.pred_aspect_ENSEMBLE==gm.aspect_expert_p1)|(gm.pred_aspect_ENSEMBLE==gm.aspect_expert_p2))
        rows.append(dict(seed=s,acc_emo=1-ee.mean(),acc_asp=1-ea.mean(),auc_emo=auc(ee,1-gm.conf_emotion_avg),auc_asp=auc(ea,1-gm.conf_aspect_avg),
            auc_joint_route=auc(ee|ea,gm.route_b.astype(int)),prec=(gm.route_b&(ee|ea)).sum()/gm.route_b.sum(),base=(ee|ea).mean()))
    L=pd.DataFrame(rows); L['lift']=L.prec/L.base; print('LENIENT (either annotator) reference'); print(L.agg(['mean','std']).T.round(3).to_string()); L.round(4).to_csv(os.path.join(OUT_DIR,'review2_lenient_reference.csv'),index=False)
# 4. CJT proxies: competence (per-model accuracy vs chance) and independence (error overlap vs independence)
rows=[]
for s in SEEDS:
    for ref,d,le,la in (('weak-test',D[s]['te'],'label','aspect'),('gold',D[s]['gm'],'emotion_gold','aspect_gold')):
        for task,lab,K in (('emotion',le,7),('aspect',la,5)):
            E=np.column_stack([(d[f'pred_{task}_{m}']!=d[lab]).values for m in MODELS]); p=1-E.mean(0)
            allw=E.all(1).mean(); indep=np.prod(1-p); ens=1-(d[f'pred_{task}_ENSEMBLE']!=d[lab]).mean()
            phi=np.mean([np.corrcoef(E[:,i],E[:,j])[0,1] for i,j in itertools.combinations(range(3),2)])
            rows.append(dict(seed=s,ref=ref,task=task,chance=1/K,acc_min=p.min(),acc_max=p.max(),acc_mean=p.mean(),ens_acc=ens,
                ens_minus_mean=ens-p.mean(),all_wrong=allw,all_wrong_if_indep=indep,overlap_ratio=allw/indep,phi_err=phi,
                condorcet_binary=3*p.mean()**2-2*p.mean()**3))
C=pd.DataFrame(rows); C.round(4).to_csv(os.path.join(OUT_DIR,'review2_cjt_proxies.csv'),index=False)
print('CJT PROXIES (4-seed mean)'); print(C.drop(columns='seed').groupby(['ref','task']).mean().round(3).T.to_string())
# 5. ablation across seeds (test set): deadlock-only / confidence-only / union, single IndoBERT + confidence
rows=[]
for s in SEEDS:
    va,t=D[s]['val'],D[s]['te']
    thE,thA=va.conf_emotion_avg.quantile(.05),va.conf_aspect_avg.quantile(.05)
    low=(t.conf_emotion_avg<thE)|(t.conf_aspect_avg<thA); dead=(t.deadlock.astype(float)>0) if t.deadlock.dtype!=bool else t.deadlock
    se,sa=va.conf_emotion_INDOBERT.quantile(.05),va.conf_aspect_INDOBERT.quantile(.05)
    sl=(t.conf_emotion_INDOBERT<se)|(t.conf_aspect_INDOBERT<sa)
    rows.append(dict(seed=s,her_full=(dead|low).mean(),her_dead=dead.mean(),her_conf=low.mean(),overlap=(dead&low).sum(),conf_only_extra=(low&~dead).sum(),her_single_conf=sl.mean(),theta_emo=thE,theta_asp=thA))
Ab=pd.DataFrame(rows); print('ABLATION across seeds'); print(Ab.round(3).to_string()); print(Ab.drop(columns='seed').agg(['mean','std']).T.round(3).to_string())
Ab.round(4).to_csv(os.path.join(OUT_DIR,'review2_ablation_allseeds.csv'),index=False)
# 6. four-seed gold accuracy for Table 2
acc=[(1-prep(D[s]['gm']).ee.mean(),1-prep(D[s]['gm']).ea.mean()) for s in SEEDS]; print('gold acc per seed (emo,asp)',np.round(acc,3).tolist(),'mean',np.mean(acc,0).round(3),'sd',np.std(acc,0,ddof=1).round(3))
# 7. same agreement subsets, weak-label reference (paired contrast: weak vs gold AUROC on identical samples)
rows=[]
for s in SEEDS:
    gm=prep(D[s]['gm']); gm['we']=gm.pred_emotion_ENSEMBLE!=gm.label; gm['wa']=gm.pred_aspect_ENSEMBLE!=gm.aspect; r=dict(seed=s)
    for nm,m,t,sc,ge,we in (('emo_agree',gm.emo_agree,'emo','conf_emotion_avg','ee','we'),('asp_agree',gm.asp_agree,'asp','conf_aspect_avg','ea','wa')):
        x=gm[m]; r[nm+'_weak']=auc(x[we],1-x[sc]); r[nm+'_gold']=auc(x[ge],1-x[sc])
    for nm,m in (('emo_disagree',~gm.emo_agree),('asp_disagree',~gm.asp_agree)):
        x=gm[m]; t='emo' if 'emo' in nm else 'asp'; sc='conf_emotion_avg' if t=='emo' else 'conf_aspect_avg'
        r[nm+'_n']=len(x); r[nm+'_gold']=auc(x['ee' if t=='emo' else 'ea'],1-x[sc])
    rows.append(r)
W=pd.DataFrame(rows); print('AGREE/DISAGREE subsets weak vs gold AUROC'); print(W.drop(columns='seed').agg(['mean','std']).T.round(3).to_string())
W.round(4).to_csv(os.path.join(OUT_DIR,'review2_agreement_weak_vs_gold.csv'),index=False)
