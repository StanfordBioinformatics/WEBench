# WHY: Compare weight-only decompositions and offsets, without evaluating the network or constructing input examples.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
v = A[:6].mean(0) - A[6:].mean(0)
U, s, _ = np.linalg.svd(F, full_matrices=False)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("row norm^2 and row-sum correlation:", np.corrcoef(np.sum(A*A,1), A.sum(1))[0,1])
print("species mean squared row norms:", np.mean(np.sum(A[:6]**2,1)), np.mean(np.sum(A[6:]**2,1)))
print("species squared centroid norms:", np.sum(A[:6].mean(0)**2), np.sum(A[6:].mean(0)**2))
print("positive/negative fc2 row norms:")
print(np.column_stack([np.linalg.norm(np.maximum(A,0),axis=1), np.linalg.norm(np.minimum(A,0),axis=1)]))
print("species products with positive and negative parts of the head:")
print(np.column_stack([np.maximum(A,0) @ v, np.minimum(A,0) @ v]))
print("species sums under fc1 spectral projection:")
for k in [3,6,8,12,16,20,32,64,128]:
    u = U[:,:k] @ (U[:,:k].T @ v)
    print(k, "norm", np.linalg.norm(u), "sum", u.sum(),
          "positive-head products", np.round(np.maximum(A,0) @ u,4))
print("fc1 spectral mode sums (first 20):", U[:,:20].sum(0))
print("conv5/conv6 bias and weight norms:")
for name in ["conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    z = np.asarray(W[name])
    print(name, "min/max/mean/std/norm", z.min(),z.max(),z.mean(),z.std(),np.linalg.norm(z))
