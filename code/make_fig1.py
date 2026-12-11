import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
plt.rcParams['font.family']='DejaVu Sans'
BL=('#dbe9f8','#2a6ab0'); GR=('#eeeeee','#555555'); OR=('#fde6d3','#d9690f'); WH=('#ffffff','#2a6ab0'); WO=('#ffffff','#d9690f')
fig=plt.figure(figsize=(13.16,12.70),dpi=100); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,96.5); ax.axis('off')
def box(x0,y0,x1,y1,c,txt='',fs=11.5,ls='-',bold=False,lw=1.6,va='center',ty=None):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle='round,pad=0,rounding_size=0.8',fc=c[0],ec=c[1],lw=lw,ls=ls))
    if txt: ax.text((x0+x1)/2,ty if ty is not None else (y0+y1)/2,txt,ha='center',va=va,fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.5)
def arrow(p,q,col='#111',ls='-',lw=1.8):
    ax.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>',color=col,lw=lw,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=16))
def line(xs,ys,col='#111',ls='-',lw=1.8): ax.plot(xs,ys,color=col,lw=lw,ls=ls,solid_capstyle='butt')
ax.text(0.3,95.2,'(a)',fontsize=15,fontweight='bold',va='center'); ax.text(0.3,64.2,'(b)',fontsize=15,fontweight='bold',va='center')
# ---- panel a
box(1.5,76,18,90,BL,'Raw UGC\nTikTok: 3,032\nYouTube: 1,781\n(4,813 comments)',bold=False)
box(23,76,40,90,GR,'(1) Pre-processing\nn = 3,803\n(after cleaning and\ndeduplication)')
arrow((18,83),(23,83)); 
box(46,82,92,94,BL,'',lw=1.6)
ax.text(69,92.3,'Split 60 / 20 / 20',ha='center',va='center',fontsize=11.5,fontweight='bold')
ax.add_patch(Rectangle((47.5,83.2),27.6,5.6,fc='#2a6ab0',ec='#1b4f87',lw=1.4)); ax.text(61.3,86,'Train 2,281',ha='center',va='center',color='white',fontsize=11)
ax.add_patch(Rectangle((75.1,83.2),8.0,5.6,fc='#8fb6e6',ec='#1b4f87',lw=1.4)); ax.text(79.1,86,'Val 761',ha='center',va='center',fontsize=10.5)
ax.add_patch(Rectangle((83.1,83.2),8.0,5.6,fc='white',ec='#1b4f87',lw=1.4)); ax.text(87.1,86,'Test 761',ha='center',va='center',fontsize=10.5)
line([40,43,43],[83,83,88]); arrow((43,88),(46,88))
box(46,64.6,92,78.6,OR,'',ls='--',lw=1.6)
ax.text(69,76.9,'Gold subset (N = 100), quota-sampled from the test set',ha='center',va='center',fontsize=11.2,fontweight='bold')
box(48,66.4,62,70.6,WO,'Expert 2',fs=11); box(48,71.6,62,75.4,WO,'Expert 1',fs=11)
box(73,67.6,90,74.6,WO,'Adjudication\n(consensus)',fs=11)
arrow((62,68.6),(73,70.0),'#111',lw=1.5); arrow((62,73.5),(73,72.2),'#111',lw=1.5)
arrow((87.1,83.2),(87.1,78.6),'#d9690f',ls='--',lw=1.8)
# ---- panel b row A
box(1.5,48,19,60,BL,'(2) Lexicon\nfirst-match\n917 keywords')
box(1.5,40.6,19,45.5,('#ffffff','#2a6ab0'),'',ls='--',lw=1.4)
ax.text(10.25,43.05,'Example: “bobrok”\n→ Angry',ha='center',va='center',fontsize=10.2,style='italic',linespacing=1.4)
line([10.25,10.25],[45.5,48],ls='--',col='#2a6ab0',lw=1.4)
box(23,50,33,58,BL,'Weak\nlabels')
arrow((19,54),(23,54))
box(37,42,68,62,BL,'',lw=1.6); ax.text(52.5,60.3,'(3) Training: 3 backbones × 2 heads (4 seeds)',ha='center',va='center',fontsize=10.2,fontweight='bold')
for k,y in enumerate((55.2,50.3,45.4)):
    box(38.5,y,48.5,y+3.9,WH,f'Backbone {k+1}',fs=10.5,lw=1.3); box(49.2,y,57.8,y+3.9,WH,'Emotion (7)',fs=10.5,lw=1.3); box(58.5,y,66.7,y+3.9,WH,'Aspect (5)',fs=10.5,lw=1.3)
arrow((33,54),(37,54))
box(72,46,92,60,BL,'(4) Ensemble\nhard voting +\nmean confidence',fs=11.2)
arrow((68,54),(72,54))
# ---- row B
ax.add_patch(Polygon([(82,40.5),(92.5,33.3),(82,26.1),(71.5,33.3)],closed=True,fc=GR[0],ec=GR[1],lw=1.6))
ax.text(82,33.3,'Routing\ndecision',ha='center',va='center',fontsize=11,fontweight='bold',linespacing=1.4)
ax.text(79.5,21.2,'Escalate if deadlock OR low confidence\n(θ = validation 5th percentile)',ha='right',va='center',fontsize=9.6,style='italic',linespacing=1.4)
arrow((82,46),(82,40.5))
box(41,35.8,62,41.6,GR,'Group A: automatic',fs=11); box(41,24.8,62,31.4,GR,'(5) Group B:\nhuman-in-the-loop (HITL)',fs=11)
line([71.5,66.5,66.5],[33.3,33.3,38.7]); arrow((66.5,38.7),(62,38.7)); line([66.5,66.5],[33.3,28.1]); arrow((66.5,28.1),(62,28.1))
box(3,27.5,24,38.5,GR,'(6) Knowledge\nbase',bold=False)
line([41,32.5],[38.7,38.7]); line([41,32.5],[28.1,28.1]); line([32.5,32.5],[28.1,38.7]); arrow((32.5,33.3),(24,33.3))
# ---- evaluation
box(8,3.8,92,17.8,GR,'',lw=1.8); ax.text(50,16.2,'Evaluation: paired label-source control and diagnostic analysis',ha='center',va='center',fontsize=11.5,fontweight='bold')
box(10,9.6,31,14.3,BL,'same gold samples\nscored vs weak labels',fs=9.8,lw=1.3); box(33,9.6,54,14.3,OR,'same gold samples\nscored vs gold labels',fs=9.8,lw=1.3,ls='--')
for i,t in enumerate(('D1 Quality','D2 Diversity','D3 Efficiency','D4 Confidence')):
    box(10+i*20.3,5,28.5+i*20.3,8.4,WH if False else ('#ffffff','#555555'),t,fs=10,lw=1.2)
box(56,9.6,90,14.3,('#ffffff','#555555'),'Δ = AUROC(weak) − AUROC(gold)\n(paired bootstrap)',fs=9.8,lw=1.2)
arrow((82,26.1),(82,17.8),'#111',ls='--',lw=1.8)
# gold reference arrow (orange dashed, evaluation only)
line([90,96.3,96.3,92.4],[71.1,71.1,10,10],col='#d9690f',ls='--',lw=1.8); ax.annotate('',xy=(92,10),xytext=(95,10),arrowprops=dict(arrowstyle='-|>',color='#d9690f',lw=1.8,mutation_scale=16))
# ---- legend
ly=1.4
box(1.5,0.4,5.5,2.4,BL,''); ax.text(6.3,1.4,'Weak-label path',va='center',fontsize=10.2)
box(21,0.4,25,2.4,OR,'',ls='--',lw=1.4); ax.text(25.8,1.4,'Gold path (dashed)',va='center',fontsize=10.2)
box(41,0.4,45,2.4,GR,''); ax.text(45.8,1.4,'Shared / routing',va='center',fontsize=10.2)
line([59,62.5],[1.4,1.4],col='#d9690f',ls='--',lw=1.8); ax.text(63.3,1.4,'Gold reference (evaluation only)',va='center',fontsize=10.2)
fig.savefig('../results/figure1.png',dpi=100)
