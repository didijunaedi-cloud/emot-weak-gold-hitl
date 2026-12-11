"""Review round 6 (M4; needs PRIVATE_DIR with the raw-text files data_with_confidence_seed*.csv and gold_consensus.csv, which are not released): sensitivity to (a) the aspect fallback (Infrastructure) and (b) the emotion priority order. Weak labels are first reproduced from the released lexicon (100% agreement). The transformer ensemble was NOT retrained; (b) uses a TF-IDF + logistic regression proxy."""
import sys,os,itertools,numpy as np,pandas as pd
import json,pathlib
HERE=os.path.dirname(os.path.abspath(__file__))
ns={'EMOSI_LIST':['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL'],'ASPECT_LIST':['PERFORMA_BATERAI','KEMUDAHAN_CHARGING','HARGA_SUBSIDI','INFRASTRUKTUR','AFTERSALES'],'RESULT_DIR':pathlib.Path('/tmp'),'json':json}
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(os.path.join(HERE,'..','lexicon','lexicon_and_labelling.py')).read(),'lex','exec'),ns)
LEX=ns['LEXICON_EV']; ASP=ns['ASPECT_LEXICON']; PRI=ns['EMOTION_PRIORITY']; APRI=ns['ASPECT_PRIORITY']
from sklearn.metrics import roc_auc_score,f1_score,accuracy_score,confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
A=os.environ['PRIVATE_DIR'].rstrip('/')+'/'
F={s:'data_with_confidence_seed%d.csv'%s for s in (42,13,27,55)}
D={s:pd.read_csv(A+f) for s,f in F.items()}
gold=pd.read_csv(A+'gold_consensus.csv')
d0=D[42]; EMO=['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']
def kw_hits(t,dct): t=str(t).lower(); return {k:sum(w in t for w in v) for k,v in dct.items()}
d0['asp_hits']=d0.text_clean.map(lambda t:sum(kw_hits(t,ASP).values())); d0['asp_match']=d0.asp_hits>0
d0['emo_set']=d0.text_clean.map(lambda t:[e for e in PRI[:-1] if any(k in str(t).lower() for k in LEX[e])])
d0['n_emo_match']=d0.emo_set.map(len)
out=[]
print('=== A. Aspect fallback ===')
for sp in ('train','val','test'):
    s=d0[d0.subset==sp]; print(sp,'n',len(s),'aspect fallback (no keyword) share %.3f'%(1-s.asp_match.mean()),'; share of weak Infrastructure labels that are fallback %.3f'%(((~s.asp_match)&(s.aspect=='INFRASTRUKTUR')).sum()/(s.aspect=='INFRASTRUKTUR').sum()))
g=gold.merge(d0[['text_clean','asp_match','asp_hits','emo_set','n_emo_match','label','aspect']].drop_duplicates('text_clean'),on='text_clean',how='left')
print('gold merged',len(g),'unmatched',g.asp_match.isna().sum())
g['asp_match']=g.asp_match.astype(bool)
print('gold aspect fallback n',(~g.asp_match).sum(),'matched n',g.asp_match.sum())
print('gold Infrastructure rate: fallback %.2f, matched %.2f'%((g[~g.asp_match].aspect_gold=='INFRASTRUKTUR').mean(),(g[g.asp_match].aspect_gold=='INFRASTRUKTUR').mean()))
rows=[]
for s in (42,13,27,55):
    ds=D[s]; t=ds[ds.subset=='test'].drop_duplicates('text_clean')[['text_clean','pred_aspect_ENSEMBLE','conf_aspect_avg','pred_emotion_ENSEMBLE','conf_emotion_avg','aspect']]
    m=g[['text_clean','aspect_gold','emotion_gold','asp_match','n_emo_match']].merge(t,on='text_clean',how='inner')
    m['err']=m.pred_aspect_ENSEMBLE!=m.aspect_gold; m['errw']=m.pred_aspect_ENSEMBLE!=m.aspect
    for name,sub in (('all',m),('keyword matched',m[m.asp_match]),('fallback (no keyword)',m[~m.asp_match])):
        auc_g=roc_auc_score(sub.err,1-sub.conf_aspect_avg) if sub.err.nunique()>1 else np.nan
        rows.append(dict(seed=s,subset=name,n=len(sub),acc_gold=1-sub.err.mean(),auroc_conf_gold=auc_g,macroF1=f1_score(sub.aspect_gold,sub.pred_aspect_ENSEMBLE,average='macro')))
R=pd.DataFrame(rows); print(R.groupby('subset')[['n','acc_gold','auroc_conf_gold','macroF1']].mean().round(3)); R.to_csv('../results/review6_aspect_subset_by_seed.csv',index=False)
R.groupby('subset')[['n','acc_gold','auroc_conf_gold','macroF1']].mean().round(4).to_csv('../results/review6_aspect_subset.csv')
# confusion Infra<->Battery by subset (seed 42)
ds=D[42]; t=ds[ds.subset=='test'].drop_duplicates('text_clean')[['text_clean','pred_aspect_ENSEMBLE']]; m=g.merge(t,on='text_clean')
for nm,sub in (('matched',m[m.asp_match]),('fallback',m[~m.asp_match])):
    e=((sub.aspect_gold=='INFRASTRUKTUR')&(sub.pred_aspect_ENSEMBLE=='PERFORMA_BATERAI')).sum(); f=((sub.aspect_gold=='PERFORMA_BATERAI')&(sub.pred_aspect_ENSEMBLE=='INFRASTRUKTUR')).sum()
    print(nm,'n',len(sub),'Infra->Battery',e,'Battery->Infra',f,'errors',(sub.aspect_gold!=sub.pred_aspect_ENSEMBLE).sum())
print('=== B. Emotion priority ===')
print('comments matching >=2 emotion classes: train/val/test %.3f / gold %.3f'%((d0.n_emo_match>=2).mean(),(g.n_emo_match>=2).mean()),'; matching >=1: %.3f'%((d0.n_emo_match>=1).mean()))
def relabel(texts,order,rng=None,weighted=False):
    r=[]
    for t,es in zip(texts,d0.emo_set if False else texts.map(lambda x:[e for e in PRI[:-1] if any(k in str(x).lower() for k in LEX[e])])):
        if not es: r.append('NETRAL')
        elif weighted:
            w=np.array([sum(k in str(t).lower() for k in LEX[e]) for e in es],float); r.append(rng.choice(es,p=w/w.sum()))
        else: r.append(min(es,key=order.index))
    return pd.Series(r,index=texts.index)
trn=d0[d0.subset=='train']; tst=d0[d0.subset=='test']
vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit(trn.text_clean); Xg=vec.transform(g.text_clean); Xtr=vec.transform(trn.text_clean)
def evaluate(name,lab_all):
    ltr=lab_all.loc[trn.index]; lg=lab_all.reindex(g.index) if False else None
    chg_all=(lab_all!=d0.label).mean(); chg_te=(lab_all.loc[tst.index]!=tst.label).mean()
    wg=relabel(g.text_clean,[]) if False else None
    clf=LogisticRegression(max_iter=2000,C=3,class_weight='balanced').fit(Xtr,ltr); p=clf.predict(Xg)
    hl=((g.emotion_gold=='SENANG')&(p=='CINTA')).sum(); fa=((g.emotion_gold=='TAKUT')&(p=='MARAH')).sum()
    return dict(order=name,weak_changed_all=chg_all,weak_changed_test=chg_te,proxy_macroF1_gold=f1_score(g.emotion_gold,p,average='macro'),proxy_acc_gold=accuracy_score(g.emotion_gold,p),Happy_to_Love=hl,Fear_to_Angry=fa)
rows=[]; base=d0.label.copy()
rows.append(evaluate('original (Angry>Sad>Fear>Love>Happy>Surprised)',base))
def lab_order(order): return relabel(d0.text_clean,order)
rows.append(evaluate('pre-patch (Happy before Love)',lab_order(['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL'])))
rows.append(evaluate('reversed',lab_order(['TERKEJUT','SENANG','CINTA','TAKUT','SEDIH','MARAH','NETRAL'])))
rng=np.random.default_rng(1); perms=[]
for i in range(10):
    o=list(rng.permutation(PRI[:-1]))+['NETRAL']; r=evaluate('random permutation %d'%(i+1),lab_order(o)); r['order']+=' ('+'>'.join(x[:3] for x in o[:6])+')'; rows.append(r)
rw=np.random.default_rng(7); rows.append(evaluate('random choice weighted by keyword hits',relabel(d0.text_clean,[],rng=rw,weighted=True)))
B=pd.DataFrame(rows); print(B.round(3).to_string(index=False)); B.round(4).to_csv('../results/review6_emotion_order.csv',index=False)
# lexicon-vs-gold under orders
rr=[]
for nm,o in (('original',PRI),('pre-patch',['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']),('reversed',['TERKEJUT','SENANG','CINTA','TAKUT','SEDIH','MARAH','NETRAL'])):
    lg=relabel(g.text_clean,o); rr.append((nm,accuracy_score(g.emotion_gold,lg),f1_score(g.emotion_gold,lg,average='macro')))
print('lexicon vs gold (acc, macro-F1):',[(a,round(b,3),round(c,3)) for a,b,c in rr])

print('=== C. lexicon-match structure, test vs gold ===')
ts=d0[d0.subset=='test']
for nm,x in (('test',ts),('gold',g)):
    print(nm,'n',len(x),'emo match>=1 %.3f'%(x.n_emo_match>=1).mean(),'emo match>=2 %.3f'%(x.n_emo_match>=2).mean(),'aspect fallback %.3f'%(1-x.asp_match.mean()))
