# WHY: Compare discrete relabellings using only a weight-derived gradient-direction model, not network behavior.
import numpy as np
from itertools import product
from scipy.stats import spearmanr
w=np.load("/work/weights.npz")
a=w["fc2_w"]; f=w["fc1_w"]; v=f.mean(1)
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
states=list(product(*[[None]+g for g in groups]))[1:]
def delta(st):
    d=np.zeros(12)
    for group,recipient in zip(groups,st):
        if recipient is not None:
            d[group]=-1
            d[recipient]=3
    return d
print("Scores are correlations with fc1 row means; None means healthy.")
for form in ["linear","sign","tanh1","tanh2","spearman"]:
    scores=[]
    for st in states:
        z=a.T@delta(st)
        if form=="sign": z=np.sign(z)
        elif form.startswith("tanh"): z=np.tanh(float(form[-1])*z/np.std(z))
        corr=spearmanr(z,v).statistic if form=="spearman" else np.corrcoef(z,v)[0,1]
        scores.append((corr,st))
    scores.sort(reverse=True,key=lambda x:x[0])
    print("\n",form, "top 8:",scores[:8])
    print("fixed B->1, C->9:",[(st,round(score,5)) for score,st in scores if st[1:]==(1,9)])
print("\nWeight-direction regression for fixed B->1,C->9, allowing group coefficients")
for r in [None]+groups[0]:
    vectors=[]
    names=[]
    for group,recipient in zip(groups,[r,1,9]):
        if recipient is not None:
            d=np.zeros(12);d[group]=-1;d[recipient]=3
            vectors.append(a.T@d);names.append(recipient)
    x=np.stack(vectors+[np.ones(128)],1)
    coeff=np.linalg.lstsq(x,v,rcond=None)[0]
    print("A",r,"coefficients",dict(zip(names+["intercept"],np.round(coeff,6))),
          "residual norm",np.linalg.norm(v-x@coeff))
