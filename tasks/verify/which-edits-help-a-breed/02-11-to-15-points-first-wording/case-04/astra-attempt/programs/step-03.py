# WHY: Analyze head weights and ReLU sign constraints derived from nonnegative pooled features.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc1 biases min/max:",a.min(),a.max())
dead=np.all(A<=0,axis=1)&(a<=0)
print("provably dead units:",np.flatnonzero(dead))
print("index bias row_norm positive_frac fc2col_norm edits(0..9)")
for k in range(128):
    print(k,round(a[k],4),round(np.linalg.norm(A[k]),4),round(np.mean(A[k]>0),3),
          round(np.linalg.norm(F[:,k]),4),np.round(D[:,k],4))
print("normalized edit correlations:\n",np.round((D@D.T)/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)),3))
print("fc2 row sums:",F.sum(axis=1))
