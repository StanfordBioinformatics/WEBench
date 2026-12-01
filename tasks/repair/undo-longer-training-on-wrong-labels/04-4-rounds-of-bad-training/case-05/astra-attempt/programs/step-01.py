# WHY: Inspect supplied weight tensors and head geometry without running the network.
import numpy as np
import os
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
np.savez('/work/original.npz', **{k: np.asarray(W[k]) for k in W})
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mislabel",W['mislabel_matrix'])
print("fc2 row weight means", B[:,:128].mean(1))
print("fc2 row weight stds", B[:,:128].std(1))
print("fc2 biases",B[:,-1])
print("fc1 weight mean/std per row quantiles", np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]),np.quantile(A[:,:128].std(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(A[:,-1],[0,.1,.25,.5,.75,.9,1]))
print("B singular",np.linalg.svd(B,compute_uv=False))
print("A singular",np.linalg.svd(A,compute_uv=False))
print("fc2 Gram", B @ B.T)
