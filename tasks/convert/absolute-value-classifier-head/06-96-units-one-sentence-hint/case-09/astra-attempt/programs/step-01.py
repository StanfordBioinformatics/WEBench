# WHY: Inspect source weights, input-domain bounds, and weight-only redundancy; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type", type(W))
print("keys", list(W.keys()))
a = {k: np.asarray(W[k], dtype=np.float64) for k in
     ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]}
np.savez("/work/source_arrays.npz", **a)
for k,x in a.items():
    print(k, x.shape, "min", x.min(), "max", x.max(), "norm", np.linalg.norm(x))
S,b,A = a["src_W"],a["src_b"],a["src_A"]
lo,hi = a["box_lo"],a["box_hi"]
mid,rad=(lo+hi)/2,(hi-lo)/2
center=S@mid+b
spread=np.abs(S)@rad
print("domain-stable positive", np.where(center-spread>=0)[0])
print("domain-stable negative", np.where(center+spread<=0)[0])
print("S singular values", np.linalg.svd(S,compute_uv=False))
print("A singular values", np.linalg.svd(A,compute_uv=False))
P=np.column_stack([S,b])
norm=np.linalg.norm(P,axis=1)
Q=P/norm[:,None]
sim=Q@Q.T
np.fill_diagonal(sim,0)
print("nearest abs cosines", np.sort(np.max(np.abs(sim),axis=1)))
print("row weight norms", norm)
print("column A norms", np.linalg.norm(A,axis=0))
print("near parallel pairs (cos > .99)")
for i in range(128):
    for j in range(i+1,128):
        if abs(sim[i,j])>.99:
            print(i,j,sim[i,j],norm[i],norm[j])
