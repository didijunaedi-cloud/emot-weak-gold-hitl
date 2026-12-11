"""Additional analyses requested by the reviewer (per-class F1, ECE, HER vs theta, lexicon agreement,
quota table, 2x2 tables, McNemar on gold, risk-coverage per seed). Writes res.pkl, CSV tables and 3 PNG figures to OUT_DIR."""
import pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from scipy.stats import fisher_exact, spearmanr, binomtest
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
g,D=load_all()
rng=np.random.default_rng(7); B=1000; n=100; BI=[rng.integers(0,n,n) for _ in range(B)]
ci=lambda x: np.nanpercentile(x,[2.5,97.5])
# ---- quota table
te=D[42]['te']; gm=D[42]['gm']
tq_e=pd.DataFrame([[EN[c],f"{(te.label==c).sum()} ({(te.label==c).mean()*100:.1f}%)",int((gm.label==c).sum()),int((gm.emotion_gold==c).sum())] for c in EMO],columns=['Class','Test set, lexicon label n (%)','Gold, lexicon label (quota) n','Gold, expert label n'])
tq_a=pd.DataFrame([[EN[c],f"{(te.aspect==c).sum()} ({(te.aspect==c).mean()*100:.1f}%)",int((gm.aspect==c).sum()),int((gm.aspect_gold==c).sum())] for c in ASP],columns=['Class','Test set, lexicon label n (%)','Gold, lexicon label n','Gold, expert label n'])
# ---- per-class F1
def pcf1(task):
    labs=EMO if task=='e' else ASP; gc='emotion_gold' if task=='e' else 'aspect_gold'; pc='pred_emotion_ENSEMBLE' if task=='e' else 'pred_aspect_ENSEMBLE'
    calc=lambda idx: np.mean([f1_score(D[s]['gm'].iloc[idx][gc],D[s]['gm'].iloc[idx][pc],labels=labs,average=None,zero_division=0) for s in SEEDS],axis=0)
    pt=calc(np.arange(n)); bs=np.array([calc(i) for i in BI]); sup=D[42]['gm'][gc].value_counts()
    sd=np.std([f1_score(D[s]['gm'][gc],D[s]['gm'][pc],labels=labs,average=None,zero_division=0) for s in SEEDS],axis=0,ddof=1)
    return pd.DataFrame([[EN[c],int(sup.get(c,0)),f"{pt[k]:.3f} ± {sd[k]:.3f}",f"[{ci(bs[:,k])[0]:.3f}, {ci(bs[:,k])[1]:.3f}]"] for k,c in enumerate(labs)],columns=['Class','n gold','F1 (mean ± SD, 4 seeds)','95% bootstrap CI'])
f1e=pcf1('e'); f1a=pcf1('a')
# ---- ECE
def ece(conf,corr,bins=10):
    e=np.linspace(0,1,bins+1); idx=np.clip(np.digitize(conf,e[1:-1]),0,bins-1); tot=0
    for b in range(bins):
        m=idx==b
        if m.any(): tot+=m.mean()*abs(corr[m].mean()-conf[m].mean())
    return tot
rowsE=[]
for task,cc,gc,wc,pc in [('Emotion','conf_emotion_avg','emotion_gold','label','pred_emotion_ENSEMBLE'),('Aspect','conf_aspect_avg','aspect_gold','aspect','pred_aspect_ENSEMBLE')]:
    eg=[ece(D[s]['gm'][cc].values,(D[s]['gm'][pc]==D[s]['gm'][gc]).values.astype(float)) for s in SEEDS]
    ew=[ece(D[s]['gm'][cc].values,(D[s]['gm'][pc]==D[s]['gm'][wc]).values.astype(float)) for s in SEEDS]
    et=[ece(D[s]['te'][cc].values,(D[s]['te'][pc]==D[s]['te'][wc]).values.astype(float)) for s in SEEDS]
    bs=[np.mean([ece(D[s]['gm'].iloc[i][cc].values,(D[s]['gm'].iloc[i][pc]==D[s]['gm'].iloc[i][gc]).values.astype(float)) for s in SEEDS]) for i in BI]; lo,hi=ci(bs)
    rowsE.append([task,f"{np.mean(et):.3f}",f"{np.mean(ew):.3f}",f"{np.mean(eg):.3f} [{lo:.3f}, {hi:.3f}]",f"{np.mean([D[s]['gm'][cc].mean() for s in SEEDS]):.3f}",f"{np.mean([(D[s]['gm'][pc]==D[s]['gm'][gc]).mean() for s in SEEDS]):.3f}"])
tE=pd.DataFrame(rowsE,columns=['Task','ECE test set vs weak label','ECE gold sample vs weak label','ECE gold sample vs gold label [95% CI]','Mean confidence (gold)','Accuracy vs gold'])
rel={}
for task,cc,gc,wc,pc in [('Emotion','conf_emotion_avg','emotion_gold','label','pred_emotion_ENSEMBLE'),('Aspect','conf_aspect_avg','aspect_gold','aspect','pred_aspect_ENSEMBLE')]:
    cg=np.concatenate([D[s]['gm'][cc].values for s in SEEDS]); kg=np.concatenate([(D[s]['gm'][pc]==D[s]['gm'][gc]).values for s in SEEDS]).astype(float)
    kw=np.concatenate([(D[s]['gm'][pc]==D[s]['gm'][wc]).values for s in SEEDS]).astype(float)
    ct=np.concatenate([D[s]['te'][cc].values for s in SEEDS]); kt=np.concatenate([(D[s]['te'][pc]==D[s]['te'][wc]).values for s in SEEDS]).astype(float)
    def curve(c,k,nb=5):
        q=np.quantile(c,np.linspace(0,1,nb+1)); idx=np.clip(np.digitize(c,q[1:-1]),0,nb-1); return [(c[idx==b].mean(),k[idx==b].mean()) for b in range(nb)]
    rel[task]=dict(gold=curve(cg,kg),goldweak=curve(cg,kw),test=curve(ct,kt,10))
# ---- HER vs theta
pcts=[1,2,5,10,15,20,30]; rowsH=[]
for p in pcts:
    r={k:[] for k in ['her_t','her_g','lift_t','lift_g','her_t_c','her_g_c','lift_t_c','lift_g_c']}
    for s in SEEDS:
        v=D[s]['val']; te_=D[s]['te']; gmm=D[s]['gm']; th_e=np.quantile(v.conf_emotion_avg,p/100); th_a=np.quantile(v.conf_aspect_avg,p/100)
        for key,df,ref in (('t',te_,('label','aspect')),('g',gmm,('emotion_gold','aspect_gold'))):
            err=((df.pred_emotion_ENSEMBLE!=df[ref[0]])|(df.pred_aspect_ENSEMBLE!=df[ref[1]])).values; low=((df.conf_emotion_avg<th_e)|(df.conf_aspect_avg<th_a)).values
            for suf,route in (('',df.deadlock.values|low),('_c',low)):
                r['her_'+key+suf].append(route.mean()); r['lift_'+key+suf].append(err[route].mean()/err.mean() if route.any() else np.nan)
    rowsH.append([f"{p}%"]+[np.nanmean(r[k]) for k in r])
Hnum=np.array([x[1:] for x in rowsH])
tH=pd.DataFrame([[x[0],f"{x[1]*100:.1f}%",f"{x[2]*100:.1f}%",f"{x[3]:.2f}",f"{x[4]:.2f}",f"{x[5]*100:.1f}%",f"{x[6]*100:.1f}%",f"{x[7]:.2f}",f"{x[8]:.2f}"] for x in rowsH],columns=['θ percentile (val)','HER test','HER gold','Lift test','Lift gold','HER test (conf. only)','HER gold (conf. only)','Lift test (conf. only)','Lift gold (conf. only)'])
# ---- lexicon agreement
rowsD=[]
def aucs(df,cc,pc,wc,gc):
    ag=(df[pc]==df[wc]).values.astype(int); co=(df[pc]==df[gc]).values.astype(int); c=df[cc].values
    return roc_auc_score(ag,c),roc_auc_score(co,c)
for task,cc,pc,wc,gc in [('Emotion','conf_emotion_avg','pred_emotion_ENSEMBLE','label','emotion_gold'),('Aspect','conf_aspect_avg','pred_aspect_ENSEMBLE','aspect','aspect_gold')]:
    per=[aucs(D[s]['gm'],cc,pc,wc,gc) for s in SEEDS]
    bs=[np.nanmean([x[0]-x[1] for x in [aucs(D[s]['gm'].iloc[i],cc,pc,wc,gc) for s in SEEDS]]) for i in BI]; lo,hi=ci(bs)
    rho=np.mean([spearmanr(D[s]['gm'][cc],(D[s]['gm'][pc]==D[s]['gm'][wc]).astype(int))[0] for s in SEEDS]); rho2=np.mean([spearmanr(D[s]['gm'][cc],(D[s]['gm'][pc]==D[s]['gm'][gc]).astype(int))[0] for s in SEEDS])
    rowsD.append([task,f"{np.mean([(D[s]['gm'][pc]==D[s]['gm'][wc]).mean() for s in SEEDS]):.2f}",f"{np.mean([(D[s]['gm'][pc]==D[s]['gm'][gc]).mean() for s in SEEDS]):.2f}",f"{np.mean([x[0] for x in per]):.3f}",f"{np.mean([x[1] for x in per]):.3f}",f"{np.nanmean([x[0]-x[1] for x in per]):+.3f} [{lo:+.3f}, {hi:+.3f}]",f"{rho:+.2f}",f"{rho2:+.2f}"])
tD=pd.DataFrame(rowsD,columns=['Task','P(prediction = lexicon label)','P(prediction = gold label)','AUROC conf → agrees with lexicon','AUROC conf → correct vs gold','Difference [95% CI]','Spearman conf~agree','Spearman conf~correct'])
# ---- 2x2 and McNemar on gold
rowsF=[];rowsM=[]
for s in SEEDS:
    gmm=D[s]['gm']; err=((gmm.pred_emotion_ENSEMBLE!=gmm.emotion_gold)|(gmm.pred_aspect_ENSEMBLE!=gmm.aspect_gold)).values; x=(gmm.route=='expert').values
    a=(~x&~err).sum();b=(~x&err).sum();c=(x&~err).sum();d=(x&err).sum(); o,p=fisher_exact([[a,b],[c,d]]); rowsF.append([s,int(a),int(b),int(c),int(d),f"{o:.2f}",f"{p:.3f}"])
    for task,tk,gc,wc in [('Emotion','emotion','emotion_gold','label'),('Aspect','aspect','aspect_gold','aspect')]:
        v=D[s]['val']; f1v={m:f1_score(v[wc],v[f'pred_{tk}_{m}'],average='macro') for m in MODELS}; best=max(f1v,key=f1v.get)
        ens=(gmm[f'pred_{tk}_ENSEMBLE']==gmm[gc]).values; bst=(gmm[f'pred_{tk}_{best}']==gmm[gc]).values
        n10=int((ens&~bst).sum()); n01=int((~ens&bst).sum()); pv=binomtest(n10,n10+n01,.5).pvalue if n10+n01>0 else 1.0
        rowsM.append([s,task,best,int((ens&bst).sum()),n10,n01,int((~ens&~bst).sum()),f"{pv:.3f}"])
tF=pd.DataFrame(rowsF,columns=['Seed','A correct','A wrong','B correct','B wrong','Odds ratio','Fisher p']); tM=pd.DataFrame(rowsM,columns=['Seed','Task','Best single (val F1)','Both correct','Ensemble only','Best only','Both wrong','McNemar exact p'])
# ---- risk-coverage
covs=np.arange(.05,1.0001,.05)
def rc(df,cc,pc,gc,idx=None):
    if idx is not None: df=df.iloc[idx]
    c=df[cc].values; e=(df[pc]!=df[gc]).values.astype(float); e=e[np.argsort(-c,kind='stable')]
    return np.array([e[:max(1,int(round(k*len(e))))].mean() for k in covs])
RC={}
for task,cc,pc,gc in [('Emotion','conf_emotion_avg','pred_emotion_ENSEMBLE','emotion_gold'),('Aspect','conf_aspect_avg','pred_aspect_ENSEMBLE','aspect_gold')]:
    per={s:rc(D[s]['gm'],cc,pc,gc) for s in SEEDS}; bs=np.array([np.mean([rc(D[s]['gm'],cc,pc,gc,i) for s in SEEDS],axis=0) for i in BI])
    RC[task]=dict(per=per,mean=np.mean(list(per.values()),axis=0),lo=np.percentile(bs,2.5,axis=0),hi=np.percentile(bs,97.5,axis=0))
sel=[0,1,3,5,9,14,19]; rowsR=[]
for task in RC:
    for s in SEEDS: rowsR.append([task,f"seed {s}"]+[f"{RC[task]['per'][s][k]*100:.0f}%" for k in sel])
    rowsR.append([task,"mean [95% CI]"]+[f"{RC[task]['mean'][k]*100:.0f}% [{RC[task]['lo'][k]*100:.0f}–{RC[task]['hi'][k]*100:.0f}]" for k in sel])
tR=pd.DataFrame(rowsR,columns=['Task','Run']+[f"{int(round(covs[k]*100))}%" for k in sel])
res=dict(tq_e=tq_e,tq_a=tq_a,f1e=f1e,f1a=f1a,tE=tE,tH=tH,tD=tD,tF=tF,tM=tM,tR=tR,rel=rel,RC=RC,Hnum=Hnum,pcts=pcts,covs=covs)
pickle.dump(res,open(os.path.join(OUT_DIR,'res.pkl'),'wb'))
for k in ['tq_e','tq_a','f1e','f1a','tE','tH','tD','tF','tM','tR']: res[k].to_csv(os.path.join(OUT_DIR,k+'.csv'),index=False)
# ---- figures
INK='#0b0b0b'; INK2='#52514e'; GRID='#e6e5e1'; S={42:'#2a78d6',13:'#eb6834',27:'#1baf7a',55:'#e87ba4'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7.4,3.3),sharey=True); cv=covs*100
for ax,task in zip(axs,['Emotion','Aspect']):
    d=RC[task]; ax.fill_between(cv,d['lo']*100,d['hi']*100,color='#d9d8d3',alpha=.55,lw=0,label='95% bootstrap band (mean)')
    for s in SEEDS: ax.plot(cv,d['per'][s]*100,color=S[s],lw=1.2,label=f'seed {s}')
    ax.plot(cv,d['mean']*100,color=INK,lw=2.2,label='mean of four seeds'); ax.axvspan(0,5.5,color='#f2f1ee',zorder=0); ax.text(5.9,3,'5% = 5 samples',fontsize=7.5,color=INK2)
    ax.set_title(task,loc='left',fontsize=10,color=INK); ax.set_xlabel('Coverage (% of gold, most confident first)'); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.grid(axis='y',color=GRID,lw=.8); ax.set_axisbelow(True)
axs[0].set_ylabel('Error rate vs gold label (%)'); h,l=axs[1].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=6,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.02)); fig.tight_layout(rect=(0,.07,1,1)); fig.savefig(os.path.join(OUT_DIR,'fig_risk_coverage_per_seed.png'),dpi=220,facecolor='white'); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.4,3.5),sharey=True)
for ax,task in zip(axs,['Emotion','Aspect']):
    r=rel[task]; ax.plot([0,1],[0,1],ls='--',color=INK2,lw=1,label='perfect calibration')
    for key,col,lab,mk in (('test','#2a78d6','test set vs lexicon label','o'),('goldweak','#1baf7a','gold sample vs lexicon label','s'),('gold','#eb6834','gold sample vs gold label','^')):
        p=np.array(r[key]); ax.plot(p[:,0],p[:,1],marker=mk,color=col,lw=1.4,ms=5,label=lab,mec='white',mew=.8)
    ax.set_title(task,loc='left',fontsize=10,color=INK); ax.set_xlabel('Mean ensemble confidence (bin)'); ax.set_xlim(.3,1.02); ax.set_ylim(0,1.02); ax.grid(color=GRID,lw=.8); ax.set_axisbelow(True)
axs[0].set_ylabel('Accuracy (bin)'); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.02)); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig(os.path.join(OUT_DIR,'fig_reliability.png'),dpi=220,facecolor='white'); plt.close(fig)
H=Hnum; px=pcts; fig,axs=plt.subplots(1,2,figsize=(7.4,3.3)); a=axs[0]
a.plot(px,H[:,0]*100,color='#2a78d6',lw=1.8,marker='o',ms=4,label='test, deadlock + confidence'); a.plot(px,H[:,1]*100,color='#eb6834',lw=1.8,marker='o',ms=4,label='gold, deadlock + confidence')
a.plot(px,H[:,4]*100,color='#2a78d6',lw=1.3,ls='--',label='test, confidence only'); a.plot(px,H[:,5]*100,color='#eb6834',lw=1.3,ls='--',label='gold, confidence only')
a.set_xlabel('Validation percentile used for θ (%)'); a.set_ylabel('Share routed to HITL, HER (%)'); a.set_title('(a) Escalation rate',loc='left',fontsize=10)
b=axs[1]; b.axhline(1,color=INK2,ls=':',lw=1); b.text(29.5,1.04,'random routing',ha='right',fontsize=7.5,color=INK2)
b.plot(px,H[:,2],color='#2a78d6',lw=1.8,marker='o',ms=4); b.plot(px,H[:,3],color='#eb6834',lw=1.8,marker='o',ms=4); b.plot(px,H[:,6],color='#2a78d6',lw=1.3,ls='--'); b.plot(px,H[:,7],color='#eb6834',lw=1.3,ls='--')
b.set_xlabel('Validation percentile used for θ (%)'); b.set_ylabel('Precision lift over base error rate'); b.set_title('(b) Routing lift',loc='left',fontsize=10); b.set_ylim(.7,4)
for ax in axs: ax.grid(color=GRID,lw=.8); ax.set_axisbelow(True)
h,l=a.get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.02)); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig(os.path.join(OUT_DIR,'fig_her_vs_theta.png'),dpi=220,facecolor='white'); plt.close(fig)
print("done; outputs in",OUT_DIR)
