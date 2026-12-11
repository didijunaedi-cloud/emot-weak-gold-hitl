import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
O='../results/'; d=Document()
st=d.styles['Normal']; st.font.name='Times New Roman'; st.font.size=Pt(10)
for s in d.sections: s.left_margin=s.right_margin=Inches(0.9); s.top_margin=s.bottom_margin=Inches(0.9)
d.add_heading('Supplementary Material',0)
d.add_paragraph('Weak versus Gold Labels: Human-in-the-Loop Routing Diagnosis for Emotion and Aspect Classification of Indonesian Text')
d.add_paragraph('All values were computed from the released prediction files (four seeds: 42, 13, 27, 55; gold N = 100) with the scripts listed in README.md. ± is the sample SD (n − 1) across seeds unless stated otherwise. HER = share of samples routed to experts.')
def table(df,title,note=None,fs=8):
    p=d.add_paragraph(); r=p.add_run(title); r.bold=True; p.paragraph_format.keep_with_next=True
    t=d.add_table(rows=1,cols=len(df.columns)); t.style='Table Grid'
    for i,c in enumerate(df.columns):
        cell=t.rows[0].cells[i]; cell.text=''; run=cell.paragraphs[0].add_run(str(c)); run.bold=True; run.font.size=Pt(fs)
    for _,row in df.iterrows():
        cells=t.add_row().cells
        for i,v in enumerate(row):
            cells[i].text=''; cells[i].paragraphs[0].add_run(str(v)).font.size=Pt(fs)
    if note: n=d.add_paragraph(note); n.runs[0].italic=True; n.runs[0].font.size=Pt(8.5)
    d.add_paragraph()
def fig(path,title,w=6.2):
    d.add_picture(path,width=Inches(w)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=d.add_paragraph(); r=p.add_run(title); r.bold=True; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
rd=lambda f:pd.read_csv(O+f)
table(rd('tq_e.csv'),'Table S1a. Gold sampling quota, emotion (quota defined on lexicon labels; weights Fear and Love ×1.5, Neutral ×0.5; targets 14/13/20/13/20/13/7).')
table(rd('tq_a.csv'),'Table S1b. Gold sampling, aspect (swap step available, 0 swaps performed).')
table(rd('f1e.csv'),'Table S2a. Per-class F1 on gold, emotion (ensemble).','Classes with n ≤ 6 gold samples have bootstrap intervals that reach 0.')
table(rd('f1a.csv'),'Table S2b. Per-class F1 on gold, aspect (ensemble).')
table(rd('tE.csv'),'Table S3. Expected calibration error (10 equal-width bins).','Mean confidence on gold far exceeds gold accuracy: confidence is overconfident against human labels.')
fig(O+'fig_reliability.png','Figure S1. Reliability diagrams.')
table(rd('tH.csv'),'Table S4. Sensitivity of routing to the low-confidence threshold (percentile of validation confidence; manuscript uses 5%).','HER = escalation share. Lift = routing precision / base error rate; 1.00 = random routing.')
fig(O+'fig_her_vs_theta.png','Figure S2. HER and precision lift versus threshold.')
t5=rd('tD.csv'); t5['Difference [95% CI]']=['+0.121 [−0.036, 0.278]','+0.251 [0.093, 0.395]']
table(t5,'Table S5. Agreement with lexicon label versus correctness against gold (four-seed mean).','CIs are from the 10,000-resample paired bootstrap used in the manuscript (seed 2026).')
t6=rd('tF.csv'); t6['Permutation p (precision, one-sided)']=['0.933','0.358','0.076','0.233']
table(t6,'Table S6. Group A (automatic) versus Group B (HITL) on gold: Fisher exact test and permutation test of routing precision, per seed.','A = accepted automatically; B = routed to HITL. 20,000 permutations (permutation_precision.py).')
table(rd('tM.csv'),'Table S7. McNemar exact test, ensemble versus best single model (IndoBERT) on gold, per seed.')
table(rd('tR.csv'),'Table S8. Risk (error rate among the accepted most-confident samples) at each coverage level on gold.','Mean rows show 95% bootstrap intervals. Coverage 5% = 5 samples.')
fig(O+'fig_risk_coverage_per_seed.png','Figure S3. Risk–coverage curves on gold, per seed.')
pw=pd.DataFrame([['0.60','25.3%','23.8%','28.4%','24.7%'],['0.65','49.3%','49.2%','59.9%','50.5%']],columns=['AUROC under H1','Power, H0-variance','Power, H0 critical value + H1 variance','Power, H1-variance','Power, Monte Carlo'])
table(pw,'Table S9a. Power to detect an AUROC > 0.5 at N = 100, error prevalence 0.83 (two-sided α = 0.05).')
pn=pd.DataFrame([['0.50',265,250,270],['0.60',275,255,270],['0.70',315,285,310],['0.80',410,360,390],['0.83',465,405,460],['0.90',730,620,710]],columns=['Error prevalence','N, H0-variance','N, H1-variance','N, Monte Carlo'])
table(pn,'Table S9b. Gold sample size for 80% power at AUROC = 0.60.')
tb=pd.DataFrame([['Lexicon labels (source)','0.1917','0.2300','0.3834','0.5300'],['TF-IDF + LR (char 2–5 n-grams, trained on lexicon labels)','0.2267','0.2700','0.4292','0.5600'],['Majority class (Neutral / Infrastructure)','0.0859','0.4300','0.1403','0.5400'],['Stratified random (training priors, mean of 2,000 draws)','0.129','0.272','0.196','0.341']],columns=['Baseline (gold, N = 100)','Emotion F1','Emotion acc.','Aspect F1','Aspect acc.'])
table(tb,'Table S10a. Baselines against gold.')
lx=pd.DataFrame([['Angry',6,14,0.17,0.07],['Sad',5,13,0.40,0.15],['Fear',22,20,0.41,0.45],['Happy',15,13,0.07,0.08],['Love',5,20,0.60,0.15],['Surprised',4,13,0.00,0.00],['Neutral',43,7,0.16,1.00],['Battery Performance',23,30,0.52,0.40],['Charging Ease',9,6,0.00,0.00],['Subsidy Price',8,10,0.50,0.40],['Infrastructure',54,48,0.65,0.73],['Aftersales',6,6,0.33,0.33]],columns=['Class','n gold','n lexicon','Lexicon recall','Lexicon precision'])
table(lx,'Table S10b. Lexicon labels against gold, per class.','Neutral precision is 1.00 because Neutral is assigned only when no keyword matches.')
ps=pd.read_csv(O+'poststrat.csv').rename(columns={'strat':'Post-stratified to test-set distribution of','emo':'Emotion error','asp':'Aspect error','joint':'Joint error','eff_n':'Effective n','unw_emo':'Unweighted emotion','unw_asp':'Unweighted aspect','unw_joint':'Unweighted joint'})
table(ps.round(3),'Table S11. Post-stratified error of the ensemble on gold (four-seed mean).','Effective n = Kish effective sample size; estimates for emotion strata rest on about 23 effective samples and are very imprecise.')

# ---- Review round 2 additions (Tables S12-S16) ----
import numpy as np
RR='../results/'
def ms(x,k=3): return f"{np.mean(x):.{k}f} ± {np.std(x,ddof=1):.{k}f}"
P=pd.read_csv(RR+'review2_poststrat_routing_perseed.csv')
rows=[]
for lab,k,kk in (('HER','HER',3),('Routing precision','prec',3),('Routing recall','rec',3),('Base joint error','base_err',3),('Precision lift','lift',2),('AUROC confidence, emotion','auc_emo',3),('AUROC confidence, aspect','auc_asp',3)):
    rows.append([lab,ms(P['unw_'+k],kk),ms(P['ps_'+k],kk),f"[{P['lo_'+k].mean():.{kk}f}; {P['hi_'+k].mean():.{kk}f}]"])
table(pd.DataFrame(rows,columns=['Metric (gold, joint error target)','Unweighted','Post-stratified (emotion lexicon strata)','Mean of per-seed 95% bootstrap bounds']),'Table S12. Routing metrics on gold after post-stratification to test-set prevalence (four-seed mean ± SD).',f'Weights = test-set prevalence / gold prevalence of the lexicon emotion class; Kish effective n = {P.neff.mean():.1f}. Bootstrap: 2,000 resamples of the gold indices per seed with fixed class weights. HER and precision are prevalence-sensitive; the lift is the ratio of precision to the (weighted) base joint error.')
A=pd.read_csv(RR+'review2_agreement_subsets.csv'); W=pd.read_csv(RR+'review2_agreement_weak_vs_gold.csv'); L=pd.read_csv(RR+'review2_lenient_reference.csv')
rows=[['Emotion, experts agreed (n = 39)',ms(W.emo_agree_weak),ms(W.emo_agree_gold)],['Aspect, experts agreed (n = 48)',ms(W.asp_agree_weak),ms(W.asp_agree_gold)],
 ['Emotion, experts disagreed (n = 61)','—',ms(W.emo_disagree_gold)],['Aspect, experts disagreed (n = 52)','—',ms(W.asp_disagree_gold)],
 ['Both tasks agreed (n = 22), emotion','—',ms(A.both_agree_auc_emo)],['Both tasks agreed (n = 22), aspect','—',ms(A.both_agree_auc_asp)]]
table(pd.DataFrame(rows,columns=['Subset of the 100 gold comments','AUROC vs weak labels (same comments)','AUROC vs gold label']),'Table S13a. AUROC of confidence by expert-agreement subset (four-seed mean ± SD).','Positive class = error, score = 1 − confidence. Seed-42 bootstrap 95% CI for the gold AUROC: emotion agreed [0.393; 0.834]; aspect agreed [0.418; 0.790]. Subsets overlap (the 22 comments agreed on both tasks are contained in both single-task subsets).')
rows=[['Accuracy',ms(L.acc_emo),ms(L.acc_asp)],['AUROC of confidence',ms(L.auc_emo),ms(L.auc_asp)],['Routing precision (joint error)',ms(L.prec),'(joint target)'],['Base joint error',ms(L.base),'(joint target)'],['Precision lift',ms(L.lift,2),'(joint target)']]
table(pd.DataFrame(rows,columns=['Lenient reference (match to either annotator)','Emotion','Aspect']),'Table S13b. Ensemble against a lenient reference (four-seed mean ± SD).','A prediction counts as correct if it equals the label of annotator 1 or annotator 2. Computed with annotator-level labels, which are not released.')
C=pd.read_csv(RR+'review2_cjt_proxies.csv'); rows=[]
for (ref,task),g in C.groupby(['ref','task']):
    rows.append([{'weak-test':'Test set vs weak labels','gold':'Gold vs gold labels'}[ref],task.capitalize(),f"{g.chance.iloc[0]:.3f}",f"{g.acc_min.mean():.3f}–{g.acc_max.mean():.3f}",ms(g.ens_acc),f"{g.ens_minus_mean.mean():+.3f}",f"{g.all_wrong.mean():.3f}",f"{g.all_wrong_if_indep.mean():.3f}",f"{g.overlap_ratio.mean():.1f}",ms(g.phi_err)])
table(pd.DataFrame(rows,columns=['Reference','Task','Chance','Single-model accuracy range','Ensemble accuracy','Ensemble − mean single','All three wrong','All three wrong if independent','Ratio','Mean pairwise error φ']),'Table S14. Proxies for the CJT assumptions (four-seed means).','Competence = per-model accuracy; independence = overlap of errors. "All three wrong if independent" is the product of the three models\' individual error rates. These are proxies; they do not test the premises of the theorem directly.',fs=7)
Ab=pd.read_csv(RR+'review2_ablation_allseeds.csv'); rows=[]
for _,r in Ab.iterrows(): rows.append([int(r.seed),f"{r.her_full:.3f}",f"{r.her_dead:.3f}",f"{r.her_conf:.3f}",int(r.overlap),int(r.conf_only_extra),f"{r.her_single_conf:.3f}",f"{r.theta_emo:.3f}",f"{r.theta_asp:.3f}"])
rows.append(['Mean ± SD',ms(Ab.her_full),ms(Ab.her_dead),ms(Ab.her_conf),f"{Ab.overlap.mean():.1f} ± {Ab.overlap.std(ddof=1):.1f}",f"{Ab.conf_only_extra.mean():.1f} ± {Ab.conf_only_extra.std(ddof=1):.1f}",ms(Ab.her_single_conf),ms(Ab.theta_emo),ms(Ab.theta_asp)])
table(pd.DataFrame(rows,columns=['Seed','HER full rule','HER deadlock only','HER confidence only','Overlap (n)','Added by confidence (n)','HER single IndoBERT + confidence','θ emotion','θ aspect']),'Table S15. Routing ablation on the test set for all four seeds (n = 761).','The single-model rule uses IndoBERT confidence only, with thresholds at the 5th percentile of its own validation confidences.',fs=7)
S16=pd.read_csv(RR+'review2_attenuation_simulation.csv'); rows=[]
for _,r in S16.iterrows():
    rows.append([r.task.capitalize(),f"{r.assumed_true_acc:.3f}",f"{r.noise_a:.3f}",f"{r.auroc_true_ref:.3f}",f"{r.auroc_noisy_ref:.3f} [{r.lo:.3f}; {r.hi:.3f}]",f"{r.observed_gold:.3f}",f"{r.auroc_agreed_subset:.3f} [{r.sub_lo:.3f}; {r.sub_hi:.3f}]",f"{r.observed_agreed:.3f} (n = {round(r.n_agreed)})"])
table(pd.DataFrame(rows,columns=['Task','Assumed true accuracy','Annotator accuracy','AUROC vs true error','Expected AUROC vs noisy single annotator [95% range]','Observed gold AUROC','Expected AUROC, agreed subset [95% range]','Observed, agreed subset']),'Table S16. Annotator-noise attenuation simulation.','Confidence is assumed to be as informative about the true error as on weak labels (AUROC 0.825 emotion, 0.836 aspect). Symmetric uniform annotator noise matched to raw expert agreement (0.39 emotion, 0.48 aspect); observed predictions and confidences of the 100 gold comments; 1,000 draws per seed, four-seed means. Ranges are 2.5th-97.5th percentiles of simulated AUROC. Code: attenuation_simulation.py.',fs=7)

# ---- Review round 3 additions (Tables S17-S21); values from results/review3_analyses_output.txt (code/review3_analyses.py) ----
table(pd.DataFrame([
 ['Emotion (K = 7)','0.238 [0.131; 0.349]','0.39','0.288','0.120 [0.023; 0.276]','0.34','0.603','0.554'],
 ['Aspect (K = 5)','0.218 [0.077; 0.350]','0.48','0.350','0.119 [0.021; 0.257]','0.32','0.673','0.510']],
 columns=['Task','Cohen kappa, quota sample [95% bootstrap CI]','Raw agreement','PABAK','Kappa reweighted to test-set prevalence of lexicon emotion classes [95% CI]','Weighted agreement','Scenario a from observed agreement','Scenario a from weighted agreement']),
 'Table S17a. Inter-expert agreement on the quota sample and under test-set prevalence weights (N = 100).',
 'Scenario a solves agreement = a^2 + (1 - a)^2/(K - 1) (independent annotators, symmetric errors); it is a scenario value, not an estimate of annotator accuracy. Weights = test-set prevalence / gold prevalence of the lexicon emotion class (the quota variable). 2,000 bootstrap resamples.',fs=7)
table(pd.DataFrame([['Angry',7,0,'0.00'],['Sad',15,2,'0.13'],['Fear',34,9,'0.26'],['Happy',25,6,'0.24'],['Love',16,1,'0.06'],['Surprised',9,3,'0.33'],['Neutral',55,18,'0.33']],
 columns=['Emotion class','Comments labelled with the class by either expert','Both experts chose the class','Share']),'Table S17b. Per-class agreement, emotion.',fs=8)
table(pd.DataFrame([
 ['Emotion','0.205','[0.128; 0.278]','[0.133; 0.275]','0.020'],
 ['Aspect','0.402','[0.267; 0.516]','[0.280; 0.513]','0.007']],
 columns=['Task','Four-seed mean macro-F1 vs gold','Bootstrap 95% CI, simple resampling','Bootstrap 95% CI, resampling within gold classes of the task','Between-seed SD']),
 'Table S18. Sampling uncertainty of the ensemble macro-F1 on gold.','Gold comments are resampled with replacement (B = 2,000), the same indices for all four seeds; the interval therefore reflects comment sampling, not training variability (which is the between-seed SD).',fs=8)
sp=[['42','0.797 / 0.836','0.954','0.442 (0.403)','0.414 (0.164)','0.464 (0.617)','0.437 (0.369)','0.325 (0.022)','0.357 (0.056)'],
 ['13','0.860 / 0.852','0.516','0.530 (0.811)','0.491 (1.000)','0.577 (0.344)','0.538 (0.650)','0.551 (0.527)','0.565 (0.398)'],
 ['27','0.912 / 0.870','0.131','0.606 (0.217)','0.581 (0.221)','0.561 (0.454)','0.471 (0.719)','0.475 (0.770)','0.489 (0.892)'],
 ['55','0.855 / 0.827','0.295','0.620 (0.098)','0.502 (1.000)','0.512 (0.869)','0.584 (0.306)','0.539 (0.634)','0.532 (0.697)']]
table(pd.DataFrame(sp,columns=['Seed','Routing precision / null mean','Stratified permutation p (precision, one-sided)','Deadlock AUROC (p)','Low-confidence flag (p)','1 - conf emotion (p)','1 - conf aspect (p)','1 - min(conf) (p)','1 - mean(conf) (p)']),
 'Table S19. Permutation tests with error labels shuffled within gold emotion classes (quota strata).','Precision: 20,000 permutations, one-sided; AUROC: 1,000 permutations, two-sided, p in brackets. Only 1 - min(conf) in seed 42 is below 0.05 (AUROC 0.325, below 0.5) and it does not pass Bonferroni correction (24 tests, 0.0021). All other p >= 0.056.',fs=7)
table(pd.DataFrame([
 ['Emotion','+0.121 [-0.036; 0.278]','+0.121 [-0.028; 0.270]'],
 ['Aspect','+0.251 [0.093; 0.395]','+0.252 [0.102; 0.391]']],
 columns=['Task','Main analysis: stratified by gold emotion class (Delta, 95% CI)','Sensitivity: stratified by the gold class of each task (Delta, 95% CI)']),
 'Table S20. Paired AUROC drop (weak minus gold), four-seed mean, B = 10,000.','Delta = AUROC against weak labels minus AUROC against gold; the same resampled indices are used for both references and all four seeds.',fs=8)
table(pd.DataFrame([['42','0.730','0.450','0.830','83 / 17'],['13','0.730','0.470','0.840','84 / 16'],['27','0.750','0.460','0.860','86 / 14'],['55','0.710','0.470','0.820','82 / 18'],['Mean','0.730','0.463','0.838','83.8 / 16.3']],
 columns=['Seed','Emotion error','Aspect error','Joint error (error on emotion or aspect)','Joint wrong / joint correct (n of 100)']),
 'Table S21. Ensemble error on the 100 gold comments, per seed.','Joint correct = the ensemble matches the adjudicated gold label on both emotion and aspect.',fs=8)
table(pd.DataFrame([
 ['A','Weak supervision / lexicon labelling','TITLE-ABS-KEY("weak supervision" OR "weak label*" OR "weakly labeled" OR "lexicon-based label*" OR "distant supervision")','6,016'],
 ['B','HITL deferral / selective classification','TITLE-ABS-KEY("human-in-the-loop" OR "learning to defer" OR "selective classification" OR "reject option" OR "abstention" OR "human review")','13,940'],
 ['C','Indonesian emotion / aspect','TITLE-ABS-KEY(("emotion" OR "aspect*") AND ("Indonesia*" OR "Bahasa"))','13,656'],
 ['D','Condorcet with ensembles / transformers','TITLE-ABS-KEY("Condorcet" AND ("ensemble" OR "BERT" OR "transformer"))','14'],
 ['E','Gold / expert validation','TITLE-ABS-KEY("gold standard" OR "expert annotat*" OR "expert label*" OR "clean validation")','(used only in combination)'],
 ['A AND B','','','36'],['A AND B AND E','','','3'],['A AND B AND C','','','0'],['(A OR B) AND C','','','5 (none a machine-learning study)']],
 columns=['Code','Concept','Scopus query','Records']),
 'Table S22. Scopus searches used for the research-gap statement (Introduction) and the Condorcet-ensemble search (Section 2.3).',
 'Scopus, searched on 7 November 2026; fields: title, abstract, keywords; filters for all queries A-E: publication years 2015-2026, English-language articles. The five records of (A OR B) AND C were read by the authors; none was a machine-learning study. The counts delimit the scope of this search and do not show that no such study exists.',fs=7)
table(pd.DataFrame([['HER','0.512','[0.332; 0.692]'],['Routing precision','0.547','[0.389; 0.853]'],['Precision lift','0.986','[0.755; 1.514]'],['AUROC, emotion','0.690','[0.494; 0.876]'],['AUROC, aspect','0.585','[0.370; 0.736]']],
 columns=['Metric (post-stratified to test-set emotion prevalence)','Four-seed mean','Bootstrap 95% CI']),
 'Table S23. Cross-seed bootstrap interval for the post-stratified routing metrics.','Gold comments resampled with replacement (B = 5,000), the same indices for all four seeds; class weights recomputed in each resample; mean over seeds per resample. Source: code/review4_analyses.py.',fs=8)
table(pd.DataFrame([['Emotion','0.84','0.34','0.554','0.824','0.585 [0.477; 0.696]','0.545'],['Emotion','0.60','0.34','0.554','0.825','0.663 [0.554; 0.769]','0.545'],['Aspect','0.885','0.32','0.510','0.835','0.553 [0.440; 0.664]','0.567'],['Aspect','0.70','0.32','0.510','0.835','0.613 [0.498; 0.725]','0.567']],
 columns=['Task','Assumed true ensemble accuracy','Agreement used (test-prevalence weighted)','Scenario a','AUROC vs true labels','AUROC vs noisy reference [95% interval]','Observed AUROC on gold']),
 'Table S24. Attenuation simulation repeated with higher annotator noise.','Same procedure as Table S16 with agreement set to the test-prevalence-weighted values (0.34, 0.32); a solves a^2 + (1 - a)^2/(K - 1) = agreement. Four-seed means. Scenario analysis, not an estimate of annotator accuracy.',fs=7)
table(pd.DataFrame([['Emotion', 'weak (test, n=761)', '0.931', '0.882', '0.050', '0.051', '0.090', '0.006', '0.018', '0.104'], ['Emotion', 'gold (n=100)', '0.894', '0.270', '0.625', '0.625', '0.591', '0.414', '0.019', '0.197'], ['Aspect', 'weak (test, n=761)', '0.956', '0.914', '0.042', '0.044', '0.071', '0.005', '0.012', '0.079'], ['Aspect', 'gold (n=100)', '0.948', '0.537', '0.410', '0.410', '0.414', '0.194', '0.029', '0.248']],columns=['Task','Reference','Mean confidence','Accuracy','Gap (conf - acc)','ECE (equal-count bins)','Brier','Reliability','Resolution','Uncertainty']),
 'Table S25. Calibration of ensemble confidence against weak labels (test set) and gold labels, with Brier decomposition.','Four-seed means; ten equal-count bins; Brier = reliability - resolution + uncertainty (binned). Against gold, the equal-count ECE equals the confidence-accuracy gap and resolution is close to zero. Source: code/review5_analyses.py.',fs=7)
fig(O+'fig_reliability_equalcount.png','Figure S4. Reliability diagrams with equal-count bins (seed 42), weak versus gold reference.')
table(pd.DataFrame([['Emotion', 'Angry', '6', '14', '0.106', '0.208', '0.140'], ['Emotion', 'Sad', '5', '9', '0.119', '0.200', '0.149'], ['Emotion', 'Fear', '22', '17', '0.452', '0.364', '0.403'], ['Emotion', 'Happy', '15', '14', '0.142', '0.133', '0.137'], ['Emotion', 'Love', '5', '17', '0.120', '0.400', '0.184'], ['Emotion', 'Surprised', '4', '10', '0.021', '0.062', '0.031'], ['Emotion', 'Neutral', '43', '19', '0.592', '0.291', '0.389'], ['Aspect', 'Battery Performance', '23', '29', '0.392', '0.511', '0.443'], ['Aspect', 'Charging Ease', '9', '7', '0.161', '0.111', '0.131'], ['Aspect', 'Subsidy Price', '8', '8', '0.402', '0.375', '0.388'], ['Aspect', 'Infrastructure', '54', '52', '0.702', '0.667', '0.684'], ['Aspect', 'Aftersales', '6', '4', '0.408', '0.333', '0.365']],columns=['Task','Class','Gold n','Predicted n (seed 42)','Precision','Recall','F1']),
 'Table S26. Per-class precision, recall and F1 of the ensemble on gold.','Precision, recall and F1 are four-seed means; counts are for seed 42. Classes with few gold samples (Surprised 4, Sad 5, Love 5, Angry 6, Aftersales 6) give unstable estimates.',fs=8)
table(pd.DataFrame([['Emotion', '0.882', '0.752', '0.270', '0.230'], ['Aspect', '0.914', '0.912', '0.537', '0.530']],columns=['Task','Ensemble = lexicon (test, n = 761)','Ensemble = lexicon (gold)','Ensemble = gold','Lexicon = gold']),
 'Table S27. Agreement of the ensemble with the lexicon label on the test set and on the gold sample.','Four-seed means. On gold the ensemble agrees with the lexicon label no more often than on the test set (emotion 0.753 vs 0.882; aspect 0.912 vs 0.914), so the quota sample is not enriched for comments on which the ensemble echoes the lexicon, although it is enriched for comments with an emotion keyword (Table S29).',fs=8)
table(pd.DataFrame([['Zero-shot LLM (models/gemini-flash-latest), single run, T = 1.0','0.218','0.281'],['Ensemble (four-seed mean)','0.205','0.402'],['TF-IDF baseline','0.227','0.429'],['Lexicon (seed 42)','0.192','0.383']],
 columns=['Method (scored against the same 100 gold labels)','Macro-F1 emotion','Macro-F1 aspect']),
 'Table S28. Exploratory zero-shot LLM baseline (single run) compared with the ensemble and the classical baselines on gold.','Single fixed prompt, Google Gemini API through the google-genai library; the alias models/gemini-flash-latest was used after models/gemini-3.8-flash returned an overload error and the underlying model version was not recorded; run on approximately 28 September 2026 at the API default temperature of 1.0 (not set explicitly), no few-shot examples, JSON output with one emotion and one aspect label. Each of the 100 gold comments was classified once; unparsable responses or requests failing after three attempts were assigned Neutral and Infrastructure. Run-to-run variation was not measured, so the comparison is descriptive and not interpreted in the main text. The exact prompt and code are in the repository.',fs=8)
table(pd.DataFrame([['Test (n = 761)','0.469','0.166','0.442','0.931'],['Gold sample (n = 100)','0.930','0.440','0.440','-'],['Train (n = 2,281)','-','-','0.424','0.895'],['Validation (n = 761)','-','-','0.435','0.914']],
 columns=['Set','Comments with >= 1 emotion keyword','Comments matching >= 2 emotion classes','Aspect fallback (no aspect keyword)','Weak Infrastructure labels that are fallback']),
 'Table S29. Lexicon-match structure of the test set and the gold sample.','Weak labels were first reproduced from the released lexicon (100% agreement with the stored labels). The quota-sampled gold set is enriched for comments with an emotion keyword (93% vs 47%) and for multi-class matches (44% vs 17%), while its aspect-fallback share equals that of the test set. Source: code/review6_m4_sensitivity.py (needs the raw-text files).',fs=8)
table(pd.DataFrame([['All','100','0.538','0.567','0.402','8','10'],['Keyword matched','56','0.415','0.542','0.374','8','2'],['Fallback (no keyword)','44','0.693','0.661','0.240','0','8']],
 columns=['Gold subset','n','Ensemble accuracy vs gold','AUROC of confidence (gold error)','Macro-F1','Infrastructure -> Battery errors (seed 42)','Battery -> Infrastructure errors (seed 42)']),
 'Table S30. Sensitivity to the aspect fallback: ensemble performance on keyword-matched versus fallback gold comments.','Four-seed means for accuracy, AUROC and macro-F1; error counts for seed 42. Gold Infrastructure rate: 70% among fallback and 41% among matched comments. The transformer ensemble was trained with the fallback labels and was not retrained; the subsets are small (n = 56 and 44).',fs=8)
table(pd.DataFrame([['original (Angry>Sad>Fear>Love>Happy>Surprised)', '0.000', '0.256', '0.320', '7', '6'], ['pre-patch (Happy before Love)', '0.034', '0.322', '0.380', '1', '6'], ['reversed', '0.166', '0.227', '0.300', '1', '2'], ['random permutation 1 (SEN>MAR>TAK>SED>TER>CIN)', '0.106', '0.314', '0.350', '0', '2'], ['random permutation 2 (TAK>CIN>TER>SEN>MAR>SED)', '0.108', '0.169', '0.260', '8', '2'], ['random permutation 3 (SED>TER>SEN>MAR>TAK>CIN)', '0.130', '0.291', '0.320', '0', '3'], ['random permutation 4 (CIN>MAR>SEN>SED>TER>TAK)', '0.050', '0.195', '0.270', '8', '5'], ['random permutation 5 (SED>SEN>CIN>TER>MAR>TAK)', '0.112', '0.294', '0.330', '0', '2'], ['random permutation 6 (CIN>SED>MAR>TAK>SEN>TER)', '0.037', '0.254', '0.320', '8', '5'], ['random permutation 7 (CIN>TER>TAK>MAR>SEN>SED)', '0.096', '0.191', '0.290', '8', '5'], ['random permutation 8 (TER>CIN>TAK>SEN>MAR>SED)', '0.123', '0.191', '0.280', '8', '2'], ['random permutation 9 (MAR>TER>CIN>SED>SEN>TAK)', '0.057', '0.231', '0.280', '6', '6'], ['random permutation 10 (MAR>TER>SEN>SED>TAK>CIN)', '0.096', '0.291', '0.330', '1', '6'], ['random choice weighted by keyword hits', '0.085', '0.274', '0.310', '4', '5']],columns=['Emotion priority order (weak labels re-derived from the lexicon)','Weak labels changed (test)','Proxy macro-F1 vs gold','Proxy accuracy vs gold','Gold Happy -> predicted Love','Gold Fear -> predicted Angry']),
 'Table S31. Sensitivity to the emotion priority order (TF-IDF + logistic regression proxy retrained on each re-derived weak labelling).','The proxy is not the transformer ensemble, which was not retrained. Gold n = 100 (25 Happy, 34 Fear). Lexicon-only accuracy against gold: 0.23 (original order), 0.33 (Happy before Love), 0.31 (reversed). 17% of comments match two or more emotion classes, so order can matter for up to 17% of weak labels.',fs=7)
d.save(O+'Supplementary_Material.docx')
