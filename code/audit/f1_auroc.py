import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from common import *
g,D=load_all()
f1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
def ms(x): x=np.array(x); return f'{x.mean():.3f}±{x.std(ddof=1):.3f}'
R={}
print('N gold per seed',[len(D[s]['gm']) for s in SEEDS],'test',[len(D[s]['te']) for s in SEEDS])
# F1
for tk,wc,gc,pk in [('emo','label','emotion_gold','pred_emotion_ENSEMBLE'),('asp','aspect','aspect_gold','pred_aspect_ENSEMBLE')]:
    fg=[f1(D[s]['gm'][gc],D[s]['gm'][pk]) for s in SEEDS]
    fw_gold=[f1(D[s]['gm'][wc],D[s]['gm'][pk]) for s in SEEDS]
    fw_test=[f1(D[s]['te'][wc],D[s]['te'][pk]) for s in SEEDS]
    ag=[accuracy_score(D[s]['gm'][gc],D[s]['gm'][pk]) for s in SEEDS]
    print(tk,'F1 gold',ms(fg),'| F1 weak on gold',ms(fw_gold),'| F1 weak on test',ms(fw_test),'| seed42 gold F1 %.4f acc %.3f'%(fg[0],ag[0]),'| mean gap vs test',np.mean(fg)-np.mean(fw_test),'vs goldweak',np.mean(fg)-np.mean(fw_gold))
# lexicon vs gold
gm=D[42]['gm']
for tk,wc,gc in [('emo','label','emotion_gold'),('asp','aspect','aspect_gold')]:
    print('lexicon',tk,'F1 %.3f acc %.3f'%(f1(gm[gc],gm[wc]),accuracy_score(gm[gc],gm[wc])))
# AUROC conf
for tk,cc,wc,gc,pk in [('emo','conf_emotion_avg','label','emotion_gold','pred_emotion_ENSEMBLE'),('asp','conf_aspect_avg','aspect','aspect_gold','pred_aspect_ENSEMBLE')]:
    a_t=[];a_gw=[];a_gg=[]
    for s in SEEDS:
        te=D[s]['te']; gm=D[s]['gm']
        a_t.append(roc_auc_score((te[pk]!=te[wc]).astype(int),1-te[cc]))
        a_gw.append(roc_auc_score((gm[pk]!=gm[wc]).astype(int),1-gm[cc]))
        a_gg.append(roc_auc_score((gm[pk]!=gm[gc]).astype(int),1-gm[cc]))
    print(tk,'AUROC test-weak',ms(a_t),'gold-weak',ms(a_gw),'gold-gold',ms(a_gg),'gw range %.3f-%.3f'%(min(a_gw),max(a_gw)),'delta mean',np.mean(a_gw)-np.mean(a_gg))
