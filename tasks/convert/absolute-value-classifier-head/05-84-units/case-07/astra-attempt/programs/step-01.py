# WHY: Inspect weights, near-duplicate units, and certified box activation bounds.
import numpy as np
from pathlib import Path
print("Available arrays:", list(W.keys()))
S = np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
cal=np.asarray(W["calibration"])
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
mu=cal.mean(axis=0)
cov=np.cov(cal,rowvar=False,bias=True)
np.savez("/work/summaries.npz",mean=mu,cov=cov)
n=np.linalg.norm(S,axis=1)
Z=np.column_stack([S,b])/n[:,None]
An=A*n
low=np.maximum(S,0)@lo + np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi + np.minimum(S,0)@lo+b
print("Norm ranges W,b,A,c:", n.min(), n.max(), b.min(), b.max(),
      np.linalg.norm(An,axis=0).min(), np.linalg.norm(An,axis=0).max(), c)
print("Box coordinate ranges:",lo.min(),lo.max(),hi.min(),hi.max())
print("Certified active:",np.where(low>=0)[0], "inactive:",np.where(high<=0)[0])
D=np.linalg.norm(Z[:,None,:]-Z[None,:,:],axis=2)
np.fill_diagonal(D,np.inf)
j=D.argmin(axis=1)
print("Unit: Wnorm, normalized b, normalized A norm, nearest unit, distance, box lower, upper")
for i in range(128):
    print(i, *(round(float(v),6) for v in [n[i],Z[i,-1],np.linalg.norm(An[:,i])]), int(j[i]),
          round(float(D[i,j[i]]),7),round(float(low[i]),4),round(float(high[i]),4))
print("Nearest distance quantiles:",np.quantile(D.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
