import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from scipy.stats import fisher_exact
from common import *
g,D=load_all()
f1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
sd=lambda x:np.std(x,ddof=1)
x=[f1(D[s]['te']['label'],D[s]['te']['pred_emotion_ENSEMBLE']) for s in SEEDS]; y=[f1(D[s]['te']['aspect'],D[s]['te']['pred_aspect_ENSEMBLE']) for s in SEEDS]
print('test F1 SD sample emo/asp %.4f %.4f ; population %.4f %.4f'%(sd(x),sd(y),np.std(x),np.std(y)))
def routing(df,ref):
    if ref=='weak': err=((df.pred_emotion_ENSEMBLE!=df.label)|(df.pred_aspect_ENSEMBLE!=df.aspect)).astype(int)
    else: err=((df.pred_emotion_ENSEMBLE!=df.emotion_gold)|(df.pred_aspect_ENSEMBLE!=df.aspect_gold)).astype(int)
    esc=(df.route=='expert'); her=esc.mean(); prec=err[esc].mean(); rec=err[esc].sum()/err.sum(); f=2*prec*rec/(prec+rec)
    return dict(her=her*100,prec=prec,rec=rec,f1=f,lift=prec/err.mean(),base=err.mean())
for ref,key in [('weak','te'),('gold','gm')]:
    rows=[routing(D[s][key],ref) for s in SEEDS]
    df=pd.DataFrame(rows)
    print(ref,'mean±sd'); print(pd.DataFrame({'mean':df.mean(),'sd':df.std(ddof=1)}).round(3).T.to_string()); print('seed42',df.iloc[0].round(3).to_dict())
print('full-data HER seed42', (D[42]['full'].route=='expert').mean())
# group counts gold seed42
gm=D[42]['gm']; err=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).astype(int)
A=gm.route=='auto'; B=~A
print('A n',A.sum(),'correct',(err[A]==0).sum(),'B n',B.sum(),'correct',(err[B]==0).sum(),'total correct',(err==0).sum())
for s in SEEDS:
    gm=D[s]['gm']; e=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).astype(int); A=gm.route=='auto'
    tab=[[ (e[A]==0).sum(),(e[A]==1).sum()],[(e[~A]==0).sum(),(e[~A]==1).sum()]]
    o,p=fisher_exact(tab); print('seed',s,'fisher OR %.3f p %.3f'%(o,p),'tab',tab)
# permutation precision
rng=np.random.default_rng(0)
for s in SEEDS:
    gm=D[s]['gm']; e=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).astype(int).values; esc=(gm.route=='expert').values
    k=esc.sum(); act=e[esc].mean(); null=np.array([e[rng.permutation(len(e))[:k]].mean() for _ in range(20000)])
    print('seed',s,'prec %.3f null %.3f sd %.3f p1 %.3f'%(act,null.mean(),null.std(),(null>=act).mean()))
