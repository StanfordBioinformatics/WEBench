# WHY: Inspect weight structure and certify pre-activation ranges over the supplied box; no network inputs are evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
np.savez("/work/source_arrays.npz", src_W=S, src_b=b, src_A=A, src_c=c,
         box_lo=lo, box_hi=hi, calibration=np.asarray(W["calibration"]))
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("Shapes:",S.shape,b.shape,A.shape,c.shape)
print("Box endpoint ranges:",(lo.min(),lo.max()),(hi.min(),hi.max()))
print("Stable positive:", np.flatnonzero(lb>=0))
print("Stable negative:", np.flatnonzero(ub<=0))
print("Crossing count:",np.sum((lb<0)&(ub>0)))
print("W singular values:",np.linalg.svd(S,compute_uv=False))
print("A singular values:",np.linalg.svd(A,compute_uv=False))
print("Per-unit: index, W norm, bias, A-column norm, lower bound, upper bound")
print(np.column_stack([np.arange(128),np.linalg.norm(S,axis=1),b,np.linalg.norm(A,axis=0),lb,ub]))
