# WHY: Attribute conv4's normalization-offset residual to class weight directions over a fixed range of algebraic centering factors.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
w=np.load("/work/weights.npz"); p=np.load("/work/path_analysis.npz"); ds=np.load("/work/directions.npz")
A=p["A4"]; b=w["conv4_b"]; s=A.sum(1)
for key in ds.files:
    D=ds[key].copy(); D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",key)
    for mu in [.3,.4,.5,.6,.7]:
        r=b+mu*s
        r-=r.mean()
        raw=D@r
        G=D@D.T
        coeff=np.linalg.solve(G+.3*np.eye(16),raw)
        print("mu",mu,"raw",np.round(raw,2),"ridge",np.round(coeff,2))
    # Sparse, negative class-path decomposition of a weight-derived residual.
    mu=.5
    r=b+mu*s; r-=r.mean()
    out=[]
    for inds in combinations(range(16),3):
        B=-D[list(inds)].T
        a,err=nnls(B,r)
        out.append((err,inds,a))
    print("Best 8 sparse weight decompositions at mu=.5:")
    for err,inds,a in sorted(out,key=lambda x:x[0])[:8]:
        print(inds,np.round(a,2),round(err,4))
print("\nResidual norm versus centering factor:")
for mu in [.3,.4,.5,.6,.7]:
    r=b+mu*s
    print(mu, r.mean(),r.std())
