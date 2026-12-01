# WHY: Check robustness of weight-only class attribution across fixed algebraic model variants.
import numpy as np
from scipy.optimize import lsq_linear
from collections import Counter
w=np.load("/work/weights_copy.npz")
dirs=np.load("/work/class_directions.npz")
A=w["conv5_w"].sum((2,3)); b=w["conv5_b"]
norm=np.linalg.norm(w["conv5_w"].reshape(128,-1),axis=1)
sets=Counter(); units=np.zeros(16,int)
details=[]
for scaling in ["equal","filter_norm"]:
    s=np.ones(128) if scaling=="equal" else np.median(norm)/norm
    for prior in [.3,.45,.6,.75]:
        for reg in [.25,1.,4.,16.]:
            mat=np.c_[A,-np.ones(128)]
            M=np.vstack([s[:,None]*mat,np.c_[np.eye(96)*np.sqrt(reg),np.zeros(96)]])
            y=np.r_[-s*b,np.full(96,prior*np.sqrt(reg))]
            x=lsq_linear(M,y,bounds=(np.r_[np.zeros(96),-1],np.r_[np.ones(96)*3,1]),tol=1e-9).x
            r=(b+mat@x)*s
            for key in dirs.files:
                D=dirs[key]*s
                D=D/np.linalg.norm(D,axis=1,keepdims=True)
                score=D@r
                coef=np.linalg.solve(D@D.T+.25*np.eye(16),score)
                ix=tuple(sorted(np.argsort(coef)[:3]))
                sets[ix]+=1; units[list(ix)]+=1
                details.append(coef)
print("Number of fixed variants:",len(details))
print("Most frequent triples:",sets.most_common(12))
print("Per-unit selection counts:",units)
C=np.array(details)
print("Per-unit coefficient quantiles (10%, median, 90%):")
print(np.round(np.c_[np.arange(16),np.quantile(C,[.1,.5,.9],axis=0).T],3))
# Independent simpler bias model: a common channel coefficient only.
print("Common-coefficient model, positive-path directions:")
D=dirs["positive/positive/positive"]
for m in [.3,.4,.5,.6,.7]:
    r=b+m*A.sum(1); r=r-r.mean()
    c=np.linalg.solve(D@D.T+.25*np.eye(16),D@r)
    print(m,np.round(c,3),"lowest",np.argsort(c)[:5])
np.savez("/work/attribution_robustness.npz",coefficients=C,selection_counts=units)
