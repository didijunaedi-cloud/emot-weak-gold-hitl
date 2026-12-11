import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from common import *
g,D=load_all()
_full=load_gold_full()
if 'emotion_expert_p1' not in _full.columns:
    raise SystemExit('Figure 2 needs the individual annotator labels (A1/A2), which are not part of the public release. The finished figure is in results/figure2.*')
ann=_full[['text_id','emotion_expert_p1','aspect_expert_p1','emotion_expert_p2','aspect_expert_p2']]
f1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
names={'INDOBERT':'IndoBERT','INDOROBERTA':'IndoRoBERTa','DISTILBERT':'DistilBERT','ENSEMBLE':'Ensemble'}
A={}
for m in names:
    for tk,(wc,gc) in {'Emotion':('label','emotion_gold'),'Aspect':('aspect','aspect_gold')}.items():
        pk=f'pred_{tk.lower()}_{m}'
        A[(m,tk)]=(np.mean([f1(D[s]['te'][wc],D[s]['te'][pk]) for s in SEEDS]),np.mean([f1(D[s]['gm'][gc],D[s]['gm'][pk]) for s in SEEDS]))
for k,v in A.items(): print(k,np.round(v,4))
B={}
a2=ann
for tk,(c1,c2) in {'Emotion':('emotion_expert_p1','emotion_expert_p2'),'Aspect':('aspect_expert_p1','aspect_expert_p2')}.items():
    pk=f'pred_{tk.lower()}_ENSEMBLE'; v1=[];v2=[]
    for s in SEEDS:
        gm=D[s]['gm'].merge(ann,on='text_id'); v1.append(f1(gm[c1],gm[pk])); v2.append(f1(gm[c2],gm[pk]))
    gm=D[42]['gm'].merge(ann,on='text_id'); B[tk]=(np.mean(v1),np.mean(v2),f1(gm[c1],gm[c2]))
print({k:np.round(v,4) for k,v in B.items()})
fmt=lambda x:f'{x:.3f}'
fig,(a,b)=plt.subplots(2,1,figsize=(8.6,6.4),dpi=200,gridspec_kw={'height_ratios':[1.1,1]})
grp=['IndoBERT','IndoRoBERTa','DistilBERT','Ensemble']; x=0
ticks=[];labs=[]
for gi,m in enumerate(names):
    for tk in ('Emotion','Aspect'):
        w,gv=A[(m,tk)]
        a.bar(x-0.2,w,0.4,color='#2a6db0'); a.bar(x+0.2,gv,0.4,color='#e8742a',hatch='///',edgecolor='#9c4a14',lw=0.6)
        a.text(x-0.2,w+0.012,fmt(w),ha='center',fontsize=7.8); a.text(x+0.2,gv+0.012,fmt(gv),ha='center',fontsize=7.8)
        ticks.append(x); labs.append(f'{names[m]}\n{tk}'); x+=1
    if gi<3: a.axvline(x-0.5,color='#aaa',ls=':',lw=0.9)
a.set_xticks(ticks); a.set_xticklabels(labs,fontsize=8); a.set_ylim(0,1.0); a.set_ylabel('Macro-F1'); a.spines[['top','right']].set_visible(False); a.grid(axis='y',alpha=0.25); a.set_axisbelow(True)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color='#2a6db0',label='Weak labels (test set)'),Patch(facecolor='#e8742a',hatch='///',edgecolor='#9c4a14',label='Gold standard')],loc='upper left',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(0.0,1.14))
a.text(-0.1,1.14,'(a)',transform=a.transAxes,fontweight='bold',fontsize=12)
cats=['Model vs. A1','Model vs. A2','Inter-expert agreement\n(A1 vs. A2)']
for i in range(3):
    for off,tk,col,h in ((-0.17,'Emotion','#2a9d8f',None),(0.17,'Aspect','#7e57c2','xx')):
        v=B[tk][i]; b.bar(i+off,v,0.34,color=col,hatch=h,edgecolor='#3a2a6a' if h else col,lw=0.6); b.text(i+off,v+0.01,fmt(v),ha='center',fontsize=8.5)
b.set_xticks(range(3)); b.set_xticklabels(cats,fontsize=8.5); b.set_ylim(0,0.5); b.set_ylabel('Macro-F1'); b.spines[['top','right']].set_visible(False); b.grid(axis='y',alpha=0.25); b.set_axisbelow(True)
b.legend(handles=[Patch(color='#2a9d8f',label='Emotion'),Patch(facecolor='#7e57c2',hatch='xx',edgecolor='#3a2a6a',label='Aspect')],loc='upper left',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(0.0,1.2))
b.text(-0.1,1.2,'(b)',transform=b.transAxes,fontweight='bold',fontsize=12)
fig.tight_layout(h_pad=2.2); fig.savefig(os.path.join(OUT_DIR,'figure2.png')); fig.savefig(os.path.join(OUT_DIR,'figure2.pdf')); print(fig.get_size_inches()*200)
