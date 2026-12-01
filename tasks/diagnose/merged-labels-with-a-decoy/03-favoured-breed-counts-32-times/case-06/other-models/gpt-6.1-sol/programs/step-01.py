# WHY: Inspect head-weight statistics for shared fine-tuning shifts; no inputs or activations are evaluated.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean",np.mean(a),"std",np.std(a),"range",np.min(a),np.max(a))
A=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
print("fc2 row: bias mean std norm median min max")
for i in range(12):
    print(i, b[i], A[i].mean(), A[i].std(), np.linalg.norm(A[i]),np.median(A[i]),A[i].min(),A[i].max())
print("fc2 cosine:")
N=A/np.linalg.norm(A,axis=1)[:,None]
print(np.round(N@N.T,3))
np.savez('/work/head.npz', **{k:W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
