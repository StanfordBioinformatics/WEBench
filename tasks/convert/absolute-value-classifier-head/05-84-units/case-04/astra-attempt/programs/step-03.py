# WHY: Analyze weight directions, global box bounds, and permitted data summaries.
import numpy as np
from scipy.spatial.distance import cdist
S,b,A,c = (W[k] for k in ("src_W","src_b","src_A","src_c"))
lo,hi = W["box_lo"], W["box_hi"]
X = W["calibration"]
mu = X.mean(axis=0)
cov = np.cov(X,rowvar=False,bias=True)
lower = np.maximum(S,0)@lo + np.minimum(S,0)@hi + b
upper = np.maximum(S,0)@hi + np.minimum(S,0)@lo + b
m = S@mu+b
sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
T = np.column_stack((S,b))
r = np.linalg.norm(T,axis=1)
U = T/r[:,None]
dist = cdist(U,U)
np.fill_diagonal(dist,np.inf)
nn = np.argmin(dist,axis=1)
print("box active:",np.flatnonzero(lower>=0))
print("box inactive:",np.flatnonzero(upper<=0))
print("nearest normalized-row distances percentiles:",
      np.percentile(dist[np.arange(128),nn],[0,10,25,50,75,90,100]))
print("i  rownorm   A_norm   bound_lo  bound_hi  mean   sd   mean/sd   nearest dist")
for i in range(128):
    print(f"{i:3d} {r[i]:7.3f} {np.linalg.norm(A[:,i]):7.3f} "
          f"{lower[i]:9.3f} {upper[i]:9.3f} {m[i]:7.3f} {sd[i]:7.3f} "
          f"{m[i]/max(sd[i],1e-30):8.2f} {nn[i]:3d} {dist[i,nn[i]]:.6f}")
np.savez("/work/analysis.npz",mu=mu,cov=cov,lower=lower,upper=upper,
         mean=m,sd=sd,T=T,U=U,r=r,dist=dist,nn=nn)
