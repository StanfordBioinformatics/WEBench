# WHY: Decompose conv4's anomalous weight-sum component into unchanged-head directions.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
z=np.load("/work/weights.npz"); a=np.load("/work/alignment.npz"); ds=np.load("/work/directions.npz")
b=z["conv4_b"]; u=a["A4"].sum(1)
G=np.repeat(np.eye(4),24,axis=0)
B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
r=proj(u)
print("rowsum ~ group intercepts + bias coefficients",np.round(np.linalg.lstsq(B,u,rcond=None)[0],4))
print("unexplained norm",np.linalg.norm(r))
for name in ["linear","headposTrue","relayTrue","relay_lastlinearTrue","relay_firstsignedTrue"]:
    d=ds[name]
    V=proj(d.T)
    V/=np.linalg.norm(V,axis=0)
    coef=np.linalg.lstsq(V,r,rcond=None)[0]
    ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
    print("\n",name)
    print("correlation",np.round(V.T@r,3))
    print("regression",np.round(coef,3))
    print("ridge",np.round(ridge,3))
    results=[]
    for ix in combinations(range(16),3):
        H=-V[:,ix]
        c,err=nnls(H,r)
        results.append((err,ix,tuple(np.round(c,3))))
    results.sort()
    print("best suppressive triplets",results[:10])
    # Pairwise class-direction correlations, to show possible ambiguity.
    print("closest direction pairs",sorted([(float(V[:,i]@V[:,j]),i,j) for i in range(16) for j in range(i)],reverse=True)[:8])
