# WHY: Inspect head rows for preserved initialization and save supplied weights for weight-only analysis.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
print("fc1 rows: index, norm, maxabs, positive fraction, bias, fc2-column norm")
for i in range(128):
    print(i, *(round(float(v),5) for v in
          [np.linalg.norm(A[i]),np.max(np.abs(A[i])),np.mean(A[i]>0),b[i],np.linalg.norm(B[:,i])]))
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),3))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
