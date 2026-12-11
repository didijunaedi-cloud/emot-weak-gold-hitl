import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
g=pd.read_csv('../data/gold_labels.csv'); g=g[g.include_in_gold]
p=pd.read_csv('../data/predictions_seed42.csv'); m=g.merge(p,on='text_id')
E=['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']; A=['PERFORMA_BATERAI','KEMUDAHAN_CHARGING','HARGA_SUBSIDI','INFRASTRUKTUR','AFTERSALES']
El=['Angry','Sad','Fear','Happy','Love','Surprised','Neutral']; Al=['Battery\nPerformance','Charging\nEase','Subsidy\nPrice','Infrastructure','Aftersales']
ce=pd.crosstab(m.emotion_gold,m.pred_emotion_ENSEMBLE).reindex(index=E,columns=E,fill_value=0).values
ca=pd.crosstab(m.aspect_gold,m.pred_aspect_ENSEMBLE).reindex(index=A,columns=A,fill_value=0).values
assert ce.sum()==100 and ca.sum()==100
fig,ax=plt.subplots(1,2,figsize=(1316/192,666/192),dpi=192,gridspec_kw={'width_ratios':[1,1.05]})
for a,mat,lab,cm,cb in ((ax[0],ce,El,'Blues',True),(ax[1],ca,Al,'Greens',True)):
    sns.heatmap(mat,annot=True,fmt='d',cmap=cm,xticklabels=[l.replace('\n',' ') for l in lab],yticklabels=lab,linewidths=.8,linecolor='white',cbar_kws={'label':'Count'},ax=a,annot_kws={'size':7})
    a.set_xlabel('Predicted label',fontsize=8); a.set_ylabel('True label (gold standard)',fontsize=8)
    a.tick_params(labelsize=7); plt.setp(a.get_xticklabels(),rotation=45,ha='right'); plt.setp(a.get_yticklabels(),rotation=0)
    a.figure.axes[-1].tick_params(labelsize=7); a.figure.axes[-1].yaxis.label.set_size(8)
ax[0].set_title('(a) Emotion',loc='left',fontsize=9,fontweight='bold'); ax[1].set_title('(b) Aspect',loc='left',fontsize=9,fontweight='bold')
fig.tight_layout(); fig.savefig('../results/figure5.png',dpi=192)
print(ce.trace(),ca.trace())
