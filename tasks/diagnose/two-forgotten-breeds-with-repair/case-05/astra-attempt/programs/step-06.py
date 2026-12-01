# WHY: Fit a stated two-direction perturbation model to weight/bias relations, using no network behavior.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load("/work/original.npz"); c=np.load("/work/contractions.npz")
S=z["conv5_w"].sum(axis=(2,3)); b=z["conv5_b"]
E=c["E"].sum(axis=2)
t=S.sum(axis=1)
ec=E-E.mean(axis=1,keepdims=True)
for mu in [0.35,0.4,0.45,0.5,0.55,0.6,0.7]:
    r=b+mu*t; r-=r.mean()
    print("mu",mu,"r std",round(float(r.std()),4))
    for lam in [0.1,1,5,20]:
        coeff=np.linalg.solve(ec@ec.T+lam*np.eye(12),ec@r)
        print(" ridge",lam,np.round(coeff,3))
    ranks=[]
    for pair in combinations(range(12),2):
        A=np.stack([np.ones(128),-ec[pair[0]],-ec[pair[1]]],axis=1)
        fit=lsq_linear(A,b+mu*t,bounds=([-np.inf,0,0],[np.inf,np.inf,np.inf]))
        ranks.append((np.linalg.norm(A@fit.x-b-mu*t),pair,fit.x))
    print("best pairs",[(p,round(float(err),3),np.round(x,3).tolist()) for err,p,x in sorted(ranks,key=lambda a:a[0])[:6]])
# Joint fitting of a common folded mean, intercept, and two suppressive class directions.
ranks=[]
for pair in combinations(range(12),2):
    A=np.stack([np.ones(128),-t,-ec[pair[0]],-ec[pair[1]]],axis=1)
    fit=lsq_linear(A,b,bounds=([-np.inf,0.25,0,0],[np.inf,0.9,np.inf,np.inf]))
    ranks.append((np.linalg.norm(A@fit.x-b),pair,fit.x))
print("joint best")
for err,p,x in sorted(ranks,key=lambda a:a[0])[:15]:
    print(p,round(float(err),4),np.round(x,4))
