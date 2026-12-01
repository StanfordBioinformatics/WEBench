# WHY: Test robustness of the weight-only diagnosis, then encode the inferred class-to-label mapping.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import product
from collections import Counter
D=np.load("/work/weights.npz")
A=D["fc2_w"]; mu=A.mean(1)
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
configs=[c for c in product(*[[None]+g for g in groups]) if c!=(None,None,None)]
indicators=[]
for cfg in configs:
    recv=np.zeros(12); rem=np.zeros(12)
    for g,c in zip(groups,cfg):
        if c is not None:
            recv[c]=1; rem[g]=1; rem[c]=0
    indicators.append((recv,rem))
def compare(v,keep):
    v=v/v.mean()
    scored=[]
    for cfg,(recv,rem) in zip(configs,indicators):
        X=np.stack([np.ones(12),-v,recv,-rem],axis=1)
        sol=lsq_linear(X[keep],mu[keep],
                      bounds=([-np.inf,0,.003,.003],[np.inf,.2,.018,.018]),tol=1e-10)
        r=mu[keep]-X[keep]@sol.x
        scored.append((float(r@r),cfg))
    return sorted(scored,key=lambda t:t[0])
centered_var=A.var(1)
features={"centered squared norm":centered_var,
          "standard deviation":np.sqrt(centered_var),
          "uncentered squared norm":np.mean(A*A,axis=1)}
for name,v in features.items():
    ranked=compare(v,np.arange(12))
    print(name,[(cfg,round(np.sqrt(s/12),6)) for s,cfg in ranked[:3]])
winners=[]
for omitted in range(12):
    ranked=compare(centered_var,np.array([i for i in range(12) if i!=omitted]))
    winners.append(ranked[0][1])
print("Leave-one-output-out winners:",Counter(winners))
labels=np.array([6,1,1,6,4,5,6,1,1,6,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Saved /work/answer.npz")
print("Training labels by original unit:",labels.tolist())
