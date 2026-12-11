import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
g,D=load_all(); covs=np.arange(5,101,5)
def risk(conf,err,idx=None):
    if idx is not None: conf,err=conf[idx],err[idx]
    o=np.argsort(-conf,kind='stable'); e=err[o]; n=len(e); return np.array([e[:int(np.ceil(c/100*n))].mean() for c in covs])
T={}
for tk,(p,gc,cc) in {'Emotion':('pred_emotion_ENSEMBLE','emotion_gold','conf_emotion_avg'),'Aspect':('pred_aspect_ENSEMBLE','aspect_gold','conf_aspect_avg')}.items():
    T[tk]=[(D[s]['gm'][cc].values,(D[s]['gm'][p]!=D[s]['gm'][gc]).values.astype(float)) for s in SEEDS]
rg=np.random.default_rng(2026); B=2000; out={}
for tk,L in T.items():
    per=np.array([risk(c,e) for c,e in L]); mean=per.mean(0)
    bs=np.array([np.mean([risk(c,e,idx) for c,e in L],axis=0) for idx in (rg.integers(0,100,100) for _ in range(B))])
    out[tk]=(per,mean,np.percentile(bs,[2.5,97.5],axis=0),np.mean([e.mean() for c,e in L]))
    print(tk,'mean',np.round(mean[[0,1,3,5,9,19]],3),'CI5%',np.round(out[tk][2][:,0],2))
col={'Emotion':'#c0392b','Aspect':'#2874a6'}
fig,ax=plt.subplots(figsize=(8.5,5.4),dpi=200)
for tk,(per,mean,ci,base) in out.items():
    for r in per: ax.plot(covs,r,color=col[tk],lw=0.8,alpha=0.35)
    ax.fill_between(covs,ci[0],ci[1],color=col[tk],alpha=0.12,lw=0)
    ax.plot(covs,mean,color=col[tk],lw=2.2,marker='o',ms=4,label=f'{tk} (mean of 4 seeds)')
    ax.axhline(base,color=col[tk],ls=':',lw=1.2)
    ax.text(101,base,f'{base:.2f}',color=col[tk],va='center',fontsize=9)
ax.axvspan(0,10,color='#999',alpha=0.12); ax.text(5,1.03,'≤10 samples',ha='center',fontsize=8,color='#555')
ax.set_xlim(0,108); ax.set_ylim(0,1.08); ax.set_xlabel('Coverage (% of most confident samples accepted)'); ax.set_ylabel('Risk (error rate among accepted samples)')
ax.grid(alpha=0.25); ax.spines[['top','right']].set_visible(False)
h,l=ax.get_legend_handles_labels(); ax.legend(h,l,loc='lower right',frameon=False,fontsize=9)
ax.text(0.99,0.02,'thin lines = individual seeds; dotted = error rate at full coverage',transform=ax.transAxes,ha='right',fontsize=7.5,color='#555') if False else None
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,'figure4.png')); fig.savefig(os.path.join(OUT_DIR,'figure4.pdf')); print(fig.get_size_inches()*200)
