# WHY: Inspect weight geometry and exact box bounds; no network is run.
import numpy as np, os
from scipy.spatial.distance import pdist, squareform
os.makedirs("/work", exist_ok=True)
print("W keys:", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in
    ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]})
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
B=np.column_stack([S,b])
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]
D=squareform(pdist(U))
np.fill_diagonal(D,np.inf)
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("array shapes:", {k: W[k].shape for k in W})
print("row norm quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("output weighted norm quantiles",np.quantile(np.linalg.norm(A,axis=0)*norm,[0,.1,.25,.5,.75,.9,1]))
print("nearest normalized row distances",np.quantile(np.min(D,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("box-stable positive:",np.flatnonzero(lb>=0),"negative:",np.flatnonzero(ub<=0))
print("box-bound ranges:",lb.min(),lb.max(),ub.min(),ub.max())
print("A singular values:",np.linalg.svd(A,compute_uv=False))
pairs=sorted((D[i,j],i,j,float((A[:,i]@A[:,j])/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))))
             for i in range(128) for j in range(i+1,128))
print("80 closest input-direction pairs:")
for p in pairs[:80]: print(p)
