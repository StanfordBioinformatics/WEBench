# WHY: Inspect supplied weight shapes, norms, and head geometry without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm",np.linalg.norm(a), "mean",a.mean(),"std",a.std(),
          "range", (a.min(),a.max()))
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(B,compute_uv=False))
print("fc2 row norms:",np.linalg.norm(W['fc2_w'],axis=1))
print("fc2 biases:",W['fc2_b'])
print("fc2 Gram:\n",np.round(W['fc2_w']@W['fc2_w'].T,3))
print("mislabel:\n",W['mislabel_matrix'])
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
