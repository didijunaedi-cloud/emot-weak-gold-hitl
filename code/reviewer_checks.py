"""Numbers needed to answer the reviewer: TF-IDF baseline (re-run), lexicon per-class, trivial baselines, Mann-Whitney sample check,
diversity metrics, ablation counts, router reproduction, four-seed paired bootstrap of the AUROC drop, final error rates."""
import itertools, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import mannwhitneyu
from common import *
g,D=load_all(); d42=D[42]; gm=d42['gm']; te=d42['te']; tr=d42['train']
print("== 1. TF-IDF (char_wb 2-5, LR balanced) trained on lexicon labels of the train split (needs comment text: private data only)")
if 'text_clean' not in tr.columns:
    print(" skipped: the public release contains no comment text; the TF-IDF numbers in the paper (emotion F1 0.2267 / acc 0.2700; aspect F1 0.4292 / acc 0.5600 on gold) were computed on the private text.")
else:
    for task,col,gc in [('emotion','label','emotion_gold'),('aspect','aspect','aspect_gold')]:
        vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),max_features=50000); X=vec.fit_transform(tr.text_clean)
        clf=LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42).fit(X,tr[col])
        pt=clf.predict(vec.transform(te.text_clean)); pg=clf.predict(vec.transform(gm.text_clean))
        print(f" {task}: test(weak) F1 {f1_score(te[col],pt,average='macro',zero_division=0):.4f} acc {accuracy_score(te[col],pt):.4f} | gold F1 {f1_score(gm[gc],pg,average='macro',zero_division=0):.4f} acc {accuracy_score(gm[gc],pg):.4f}")
print("\n== 2. Lexicon labels vs gold: per-class recall / precision, accuracy, macro-F1")
for task,labs,gc,wc in [('emotion',EMO,'emotion_gold','label'),('aspect',ASP,'aspect_gold','aspect')]:
    print(f" {task}: lexicon acc {accuracy_score(gm[gc],gm[wc]):.2f}, macro-F1 {f1_score(gm[gc],gm[wc],average='macro',zero_division=0):.4f}")
    for c in labs:
        ng=(gm[gc]==c).sum(); nw=(gm[wc]==c).sum(); hit=((gm[gc]==c)&(gm[wc]==c)).sum()
        print(f"   {EN[c]:<20} n_gold {ng:3d} n_lex {nw:3d} recall {hit/max(ng,1):.2f} precision {hit/max(nw,1):.2f}")
print("\n== 3. Trivial baselines on gold (prior from the train-split lexicon labels)")
for task,labs,gc,wc in [('emotion',EMO,'emotion_gold','label'),('aspect',ASP,'aspect_gold','aspect')]:
    maj=tr[wc].value_counts().index[0]; p=np.full(len(gm),maj)
    print(f" {task}: majority = {maj}: acc {accuracy_score(gm[gc],p):.3f} F1 {f1_score(gm[gc],p,average='macro',zero_division=0):.4f}")
    pri=tr[wc].value_counts(normalize=True).reindex(labs).fillna(0).values; rg=np.random.default_rng(0); A_=[];F_=[]
    for _ in range(2000):
        pp=rg.choice(labs,size=len(gm),p=pri); A_.append(accuracy_score(gm[gc],pp)); F_.append(f1_score(gm[gc],pp,average='macro',labels=labs,zero_division=0))
    print(f"        stratified random: acc {np.mean(A_):.3f} F1 {np.mean(F_):.3f}")
print("\n== 4. Mann-Whitney, confidence of automatic (A) vs HITL (B) samples, seed 42, emotion confidence")
for nm,df in (("test n=761",te),("gold n=100",gm)):
    x=df.route=='expert'; c=df.conf_emotion_avg; u=mannwhitneyu(c[~x],c[x],method='asymptotic')
    print(f" {nm}: medians A {c[~x].median():.3f} B {c[x].median():.3f}, nA {(~x).sum()} nB {x.sum()}, p {u.pvalue:.2e}, rank-biserial {1-2*u.statistic/((~x).sum()*x.sum()):.3f}")
print("\n== 5. Diversity (test set); SD over the 12 model-pair x seed combinations")
for tk,gc in (('emotion','label'),('aspect','aspect')):
    k=[];q=[];dr=[]
    for s in SEEDS:
        t=D[s]['te']
        for a,b in itertools.combinations(MODELS,2):
            pa,pb=t[f'pred_{tk}_{a}'],t[f'pred_{tk}_{b}']; k.append(cohen_kappa_score(pa,pb)); dr.append((pa!=pb).mean())
            ca,cb=(pa==t[gc]),(pb==t[gc]); n11=(ca&cb).sum();n00=(~ca&~cb).sum();n10=(ca&~cb).sum();n01=(~ca&cb).sum(); q.append((n11*n00-n10*n01)/(n11*n00+n10*n01))
    print(f" {tk}: kappa {np.mean(k):.3f} ± {np.std(k,ddof=1):.3f} ({min(k):.3f}-{max(k):.3f}); Yule Q {np.mean(q):.3f} ± {np.std(q,ddof=1):.3f}; disagreement {np.mean(dr)*100:.1f}%")
print("\n== 6. Ablation counts, seed 42 (test)")
dl=te.deadlock.astype(bool); lc=te.lowconf.astype(bool); print(f" deadlock {dl.sum()} ({dl.mean()*100:.2f}%), lowconf {lc.sum()} ({lc.mean()*100:.2f}%), overlap {(dl&lc).sum()}, union {(dl|lc).sum()}, confidence only outside deadlock {(lc&~dl).sum()}")
print("\n== 7. Routing metrics, four seeds (HER = share routed to HITL), sample SD (n-1)")
rows=[]
for s in SEEDS:
    t=D[s]['te']; gmm=D[s]['gm']; r={}
    for nm,df,ref in (('test',t,('label','aspect')),('gold',gmm,('emotion_gold','aspect_gold'))):
        err=((df.pred_emotion_ENSEMBLE!=df[ref[0]])|(df.pred_aspect_ENSEMBLE!=df[ref[1]])).values; x=(df.route=='expert').values
        pr=err[x].mean(); rc=(x&err).sum()/err.sum(); r.update({nm+'_her':x.mean(),nm+'_prec':pr,nm+'_rec':rc,nm+'_f1':2*pr*rc/(pr+rc),nm+'_lift':pr/err.mean(),nm+'_err':err.mean()})
    rows.append(r)
R=pd.DataFrame(rows,index=SEEDS); print(pd.DataFrame({'mean':R.mean(),'sample SD':R.std(ddof=1)}).round(4).to_string())
print("\n== 8. Final error rates vs gold (four-seed mean) and paired bootstrap of the AUROC drop (weak -> gold), same indices for all seeds")
for t,(a,b) in {'emotion':('pred_emotion_ENSEMBLE','emotion_gold'),'aspect':('pred_aspect_ENSEMBLE','aspect_gold')}.items():
    print(f" {t}: error {np.mean([(D[s]['gm'][a]!=D[s]['gm'][b]).mean() for s in SEEDS]):.4f}")
print(f" joint: error {np.mean([((D[s]['gm'].pred_emotion_ENSEMBLE!=D[s]['gm'].emotion_gold)|(D[s]['gm'].pred_aspect_ENSEMBLE!=D[s]['gm'].aspect_gold)).mean() for s in SEEDS]):.4f}")
G={s:dict(ce=D[s]['gm'].conf_emotion_avg.values,ca=D[s]['gm'].conf_aspect_avg.values,we=(D[s]['gm'].pred_emotion_ENSEMBLE!=D[s]['gm'].label).values,ge=(D[s]['gm'].pred_emotion_ENSEMBLE!=D[s]['gm'].emotion_gold).values,wa=(D[s]['gm'].pred_aspect_ENSEMBLE!=D[s]['gm'].aspect).values,ga=(D[s]['gm'].pred_aspect_ENSEMBLE!=D[s]['gm'].aspect_gold).values) for s in SEEDS}
au=lambda y,c: roc_auc_score(y,-c)
print(f" point drop: emotion {np.mean([au(d['we'],d['ce'])-au(d['ge'],d['ce']) for d in G.values()]):.4f}, aspect {np.mean([au(d['wa'],d['ca'])-au(d['ga'],d['ca']) for d in G.values()]):.4f}")
rg=np.random.default_rng(2026); Bn=2000; de=[];da=[]
for _ in range(Bn):
    idx=rg.integers(0,100,100); e=[];a=[]
    for d in G.values():
        try: e.append(au(d['we'][idx],d['ce'][idx])-au(d['ge'][idx],d['ce'][idx])); a.append(au(d['wa'][idx],d['ca'][idx])-au(d['ga'][idx],d['ca'][idx]))
        except ValueError: pass
    de.append(np.mean(e) if e else np.nan); da.append(np.mean(a) if a else np.nan)
print(f" bootstrap ({Bn} resamples) 95% CI: emotion {np.nanpercentile(de,[2.5,97.5]).round(3)}, aspect {np.nanpercentile(da,[2.5,97.5]).round(3)}  (the manuscript uses a 10,000-resample run: emotion [-0.036, 0.278], aspect [0.093, 0.395])")
print("\n== 9. Logistic router (exploratory, trained on gold): features deadlock, lowconf, 1-conf_emo, 1-conf_asp, 1-min, text length in words; standardized, 5-fold CV (random_state = seed)")
aucs=[]
for s in SEEDS:
    gmm=D[s]['gm']; ce,ca=gmm.conf_emotion_avg,gmm.conf_aspect_avg
    X=np.column_stack([gmm.deadlock.astype(int),gmm.lowconf.astype(int),1-ce,1-ca,1-np.minimum(ce,ca),gmm.n_words]).astype(float)
    y=((gmm.pred_emotion_ENSEMBLE!=gmm.emotion_gold)|(gmm.pred_aspect_ENSEMBLE!=gmm.aspect_gold)).astype(int).values
    p=cross_val_predict(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=s),method='predict_proba')[:,1]; aucs.append(roc_auc_score(y,p))
print(f" per-seed AUROC {np.round(aucs,3).tolist()}  mean {np.mean(aucs):.3f}  sample SD {np.std(aucs,ddof=1):.3f}  population SD {np.std(aucs,ddof=0):.3f}")
