import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from common import *
g,D=load_all()
def stat(v): return np.mean(v),np.std(v,ddof=1)
# (a) confidence vs per-task error
A={}
for k,(sub,ref,p,c) in {'tw_e':('te','label','pred_emotion_ENSEMBLE','conf_emotion_avg'),'tw_a':('te','aspect','pred_aspect_ENSEMBLE','conf_aspect_avg'),'gw_e':('gm','label','pred_emotion_ENSEMBLE','conf_emotion_avg'),'gw_a':('gm','aspect','pred_aspect_ENSEMBLE','conf_aspect_avg'),'gg_e':('gm','emotion_gold','pred_emotion_ENSEMBLE','conf_emotion_avg'),'gg_a':('gm','aspect_gold','pred_aspect_ENSEMBLE','conf_aspect_avg')}.items():
    A[k]=stat([roc_auc_score((D[s][sub][p]!=D[s][sub][ref]).values,-D[s][sub][c].values) for s in SEEDS])
# (b) six routing signals vs joint error
sig={'Deadlock':lambda d:d.deadlock.astype(float),'Low-conf':lambda d:d.lowconf.astype(float),'1 − conf$_{emo}$':lambda d:1-d.conf_emotion_avg,'1 − conf$_{asp}$':lambda d:1-d.conf_aspect_avg,'1 − min':lambda d:1-np.minimum(d.conf_emotion_avg,d.conf_aspect_avg),'1 − mean':lambda d:1-(d.conf_emotion_avg+d.conf_aspect_avg)/2}
B={}
for k,f in sig.items():
    w=[];gd=[]
    for s in SEEDS:
        te=D[s]['te'];gm=D[s]['gm']
        w.append(roc_auc_score(((te.pred_emotion_ENSEMBLE!=te.label)|(te.pred_aspect_ENSEMBLE!=te.aspect)).values,f(te).values))
        gd.append(roc_auc_score(((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).values,f(gm).values))
    B[k]=(stat(w),stat(gd))
print({k:np.round(v,3).tolist() for k,v in A.items()}); print({k:np.round(v,3).tolist() for k,v in B.items()})
plt.rcParams.update({'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(10.4,5.4),dpi=300,gridspec_kw={'width_ratios':[1,1.05]})
rows=[('Test – weak\n(n = 761)','tw'),('Gold – weak\n(n = 100)','gw'),('Gold – gold\n(n = 100)','gg')]
cE,cA='#1b7f79','#8e44ad'
for i,(lab,k) in enumerate(rows):
    y=len(rows)-1-i
    for off,t,col,mk in ((0.16,'e',cE,'o'),(-0.16,'a',cA,'D')):
        m,sd=A[f'{k}_{t}']; a.errorbar(m,y+off,xerr=sd,fmt=mk,color=col,ms=7,capsize=3,lw=1.6)
        a.text(m+sd+0.012,y+off,f'{m:.3f}',va='center',fontsize=10,color=col,fontweight='bold')
a.axvline(0.5,color='#555',ls='--',lw=1); a.text(0.5,2.62,'chance',ha='center',fontsize=9,color='#555')
a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows][::-1]); a.set_xlim(0.2,0.95); a.set_ylim(-0.6,2.75)
a.set_xlabel('AUROC of confidence against task error'); a.grid(axis='x',alpha=0.3); a.spines[['top','right']].set_visible(False)
a.plot([],[],'o',color=cE,label='Emotion'); a.plot([],[],'D',color=cA,label='Aspect'); a.legend(loc='lower left',frameon=False,fontsize=9.5,bbox_to_anchor=(0.0,-0.02)) if False else a.legend(loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(0.02,1.1))

names=list(B)
for i,n in enumerate(names):
    y=len(names)-1-i; (mw,sw),(mg,sg)=B[n]
    b.errorbar(mw,y,xerr=sw,fmt='o',color='#2e75b6',ms=7,capsize=3,lw=1.6); b.text(mw+sw+0.012,y,f'{mw:.3f}',va='center',fontsize=10,color='#2e75b6',fontweight='bold')
    b.errorbar(mg,y,xerr=sg,fmt='s',mfc='white',color='#c55a11',ms=7,capsize=3,lw=1.6); b.text(mg-sg-0.012,y,f'{mg:.3f}',va='center',ha='right',fontsize=10,color='#c55a11',fontweight='bold')
    b.plot([mg+sg,mw-sw],[y,y],color='#999',ls=':',lw=1)
b.axvline(0.5,color='#555',ls='--',lw=1); b.set_yticks(range(len(names))); b.set_yticklabels(names[::-1]); b.set_xlim(0.2,0.95); b.set_ylim(-0.6,len(names)-0.4)
b.set_xlabel('AUROC of routing signal against joint error'); b.grid(axis='x',alpha=0.3); b.spines[['top','right']].set_visible(False)
b.plot([],[],'o',color='#2e75b6',label='Weak (n = 761)'); b.plot([],[],'s',mfc='white',color='#c55a11',label='Gold (n = 100)'); b.legend(loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(0.02,1.1))

fig.tight_layout(rect=(0.02,0,1,1)); fig.text(0.005,0.965,'(a)',fontweight='bold',fontsize=14); fig.text(0.505,0.965,'(b)',fontweight='bold',fontsize=14); fig.savefig(os.path.join(OUT_DIR,'figure3.png')); fig.savefig(os.path.join(OUT_DIR,'figure3.pdf')); print(fig.get_size_inches()*300)
