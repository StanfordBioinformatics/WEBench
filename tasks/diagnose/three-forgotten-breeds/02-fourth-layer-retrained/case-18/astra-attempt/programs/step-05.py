# WHY: Decompose a weight-only normalization discrepancy into downstream class directions, and compare sparse weight reconstructions.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
ds=np.load("/work/directions.npz")
base=np.c_[np.ones(96),-M.sum(1)]
for name in ["linear","posfc2","posfc1","posconv6"]:
    D=ds[name]-ds[name].mean(0)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    for reg in [0.,0.1,1.]:
        X=np.c_[base,D.T]
        P=np.zeros((16,18)); P[:,2:]=np.eye(16)*np.sqrt(reg)
        c=np.linalg.lstsq(np.r_[X,P],np.r_[b,np.zeros(16)],rcond=None)[0]
        print(name,"ridge",reg,"intercept/mean",np.round(c[:2],3),
              "resid norm",round(np.linalg.norm(b-X@c),3))
        print("class coefficients",np.round(c[2:],3))
        print("lowest",np.argsort(c[2:])[:6].tolist())
    results=[]
    for subset in combinations(range(16),3):
        X=np.c_[base,-D[list(subset)].T]
        c=lsq_linear(X,b,bounds=([-np.inf,0.15,0,0,0],[np.inf,0.8,np.inf,np.inf,np.inf])).x
        results.append((float(np.sum((b-X@c)**2)),subset,c))
    results.sort(key=lambda x:x[0])
    print("Best sparse weight reconstructions:",name)
    for e,s,c in results[:8]:
        print(s,round(e,3),np.round(c,3))
