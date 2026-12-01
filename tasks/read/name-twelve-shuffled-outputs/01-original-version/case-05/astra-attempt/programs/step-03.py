# WHY: Examine head-weight structure and possible preserved initialization, using only supplied tensors.
import numpy as np, importlib.util
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
print("torch available:", importlib.util.find_spec("torch") is not None)
print("fc1 row statistics: index, norm, maxabs, positive fraction, bias, fc2 column norm")
for i in range(128):
    print(i, *(round(float(v),5) for v in
          [np.linalg.norm(A[i]),np.max(np.abs(A[i])),np.mean(A[i]>0),b[i],np.linalg.norm(B[:,i])]))
print("fc2 column-mean range:", B.mean(0).min(),B.mean(0).max())
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),3))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
