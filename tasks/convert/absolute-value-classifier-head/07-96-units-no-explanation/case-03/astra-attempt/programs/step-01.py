# WHY: Inspect weight structure and rigorous pre-activation bounds over the supplied box; no network is run.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("arrays:", {k: (v.shape, str(v.dtype)) for k,v in W.items()})
S, b, A, c = (W[k] for k in ("src_W","src_b","src_A","src_c"))
lo, hi = W["box_lo"], W["box_hi"]
mid, rad = (lo+hi)/2, (hi-lo)/2
zmid, zr = S@mid+b, np.abs(S)@rad
lb, ub = zmid-zr, zmid+zr
print("box ranges", np.min(lo), np.max(lo), np.min(hi), np.max(hi))
print("stable positive:", np.where(lb>=0)[0])
print("stable negative:", np.where(ub<=0)[0])
print("W singular values:", np.linalg.svd(S,compute_uv=False))
print("A singular values:", np.linalg.svd(A,compute_uv=False))
T = np.column_stack([S,b])
tn = np.linalg.norm(T,axis=1)
an = np.linalg.norm(A,axis=0)
Tn = T/np.maximum(tn[:,None],1e-300)
corr = Tn@Tn.T
np.fill_diagonal(corr,0)
pairs = sorted([(abs(corr[i,j]),i,j,corr[i,j]) for i in range(128) for j in range(i)], reverse=True)
print("closest augmented-row pairs:", pairs[:55])
print("unit i, augmented norm, output norm, box lower, box upper:")
for i in range(128):
    print(i, *[round(float(v),6) for v in (tn[i],an[i],lb[i],ub[i])])
np.savez("/work/source_arrays.npz", **{k:W[k] for k in W})
