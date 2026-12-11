"""One-sided permutation test: is the precision of HITL routing on gold (share of escalated samples that are jointly wrong) higher than random routing of the same size?"""
import numpy as np
from common import *
g,D=load_all(); rg=np.random.default_rng(2026); B=20000
for s in SEEDS:
    gm=D[s]['gm']; err=((gm.pred_emotion_ENSEMBLE!=gm.emotion_gold)|(gm.pred_aspect_ENSEMBLE!=gm.aspect_gold)).values
    x=(gm.route=='expert').values; k=x.sum(); obs=err[x].mean()
    null=np.array([err[rg.permutation(len(err))[:k]].mean() for _ in range(B)])
    print(f"seed {s}: escalated {k}, precision {obs:.3f}, null mean {null.mean():.3f} (SD {null.std(ddof=1):.3f}), one-sided p {(1+(null>=obs).sum())/(B+1):.3f}")
