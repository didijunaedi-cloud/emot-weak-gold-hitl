"""Power analysis for a single AUROC against the null AUROC = 0.5 (confidence vs error).
Analytic: Hanley & McNeil (1982) standard error, two-sided alpha = 0.05, with the variance evaluated
under the null (conservative) or under the alternative. Monte Carlo: binormal scores, Mann-Whitney test.
Usage: python power_analysis.py   (needs numpy, scipy)"""
import numpy as np
from scipy.stats import norm, mannwhitneyu
Z=norm.ppf(0.975)
def se(a,npos,nneg):
    q1=a/(2-a); q2=2*a*a/(1+a)
    return np.sqrt((a*(1-a)+(npos-1)*(q1-a*a)+(nneg-1)*(q2-a*a))/(npos*nneg))
def power(auc,n,prev,var='null'):
    npos=n*prev; nneg=n-npos
    s0=se(.5,npos,nneg); s1=se(auc,npos,nneg)
    if var=='null': return float(norm.cdf((auc-.5)/s0-Z))          # variance under H0 in both terms
    if var=='mixed': return float(norm.cdf((auc-.5-Z*s0)/s1))       # H0 critical value, H1 variance
    if var=='alt': return float(norm.cdf((auc-.5)/s1-Z))            # variance under H1 in both terms
def n_for(auc,prev,var,target=.8):
    return next(n for n in range(20,5000,5) if power(auc,n,prev,var)>=target)
def mc_power(auc,n,prev,reps=4000,seed=0):
    rng=np.random.default_rng(seed); d=np.sqrt(2)*norm.ppf(auc); npos=int(round(n*prev)); nneg=n-npos; hit=0
    for _ in range(reps):
        pos=rng.normal(0,1,npos); neg=rng.normal(d,1,nneg)   # error samples get LOWER confidence: shift correct up
        p=mannwhitneyu(neg,pos,alternative='two-sided',method='asymptotic').pvalue
        hit+= p<.05
    return hit/reps
def mc_n(auc,prev,target=.8,reps=2000):
    for n in range(40,1500,10):
        if mc_power(auc,n,prev,reps)>=target: return n
if __name__=='__main__':
    print("Power at N = 100, error prevalence 0.83")
    for a in (.60,.65):
        print(f" AUROC {a}: H0-variance {power(a,100,.83,'null'):.3f} | H0 crit + H1 var {power(a,100,.83,'mixed'):.3f} | H1-variance {power(a,100,.83,'alt'):.3f} | Monte Carlo {mc_power(a,100,.83):.3f}")
    print("N for 80% power at AUROC 0.60")
    for prev in (.5,.6,.7,.8,.83,.9):
        print(f" prevalence {prev:.2f}: H0-var {n_for(.6,prev,'null')} | H1-var {n_for(.6,prev,'alt')} | Monte Carlo {mc_n(.6,prev)}")
