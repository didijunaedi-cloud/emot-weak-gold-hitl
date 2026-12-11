import sys; sys.path.insert(0,'..')
import numpy as np, pandas as pd
from common import *
g,D=load_all(); va=D[42]['val']; te=D[42]['te']
def her_conf(ms,q=.05,dead=False):
    ce=lambda d:d[[f'conf_emotion_{m}' for m in ms]].mean(axis=1); ca=lambda d:d[[f'conf_aspect_{m}' for m in ms]].mean(axis=1)
    te_,ta_=ce(va).quantile(q),ca(va).quantile(q)
    low=(ce(te)<te_)|(ca(te)<ta_)
    if dead:
        nd=sum(te[[f'pred_{t}_{m}' for m in ms]].nunique(axis=1)-1 for t in ('emotion','aspect')); low=low|(nd>=1)
    return low.mean()
print('single INDOBERT conf only',her_conf(['INDOBERT']),'with deadlock(none)')
for pair in [['INDOBERT','INDOROBERTA'],['INDOBERT','DISTILBERT']]:
    print(pair,'conf only',round(her_conf(pair),3),'conf+deadlock',round(her_conf(pair,dead=True),3))
for q in [.05,.1,.2,.3,.4]:
    print('single q',q,round(her_conf(['INDOBERT'],q),3))
