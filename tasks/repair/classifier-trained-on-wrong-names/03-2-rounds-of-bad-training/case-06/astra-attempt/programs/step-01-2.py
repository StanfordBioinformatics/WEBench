# WHY: Inspect supplied weight statistics and head geometry using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
A=np.column_stack([W['fc1_w'], W['fc1_b']])
B=np.column_stack([W['fc2_w'], W['fc2_b']])
print("fc2 biases", W['fc2_b'])
print("fc1 biases", W['fc1_b'])
print("fc2 row norms", np.linalg.norm(B, axis=1))
print("fc2 row means", B[:,:128].mean(axis=1))
print("fc2 Gram\n", B@B.T)
print("fc2 singular values", np.linalg.svd(B, compute_uv=False))
print("fc1 singular values", np.linalg.svd(A, compute_uv=False))
print("mislabel\n", W['mislabel_matrix'])
np.savez('/work/source_head.npz', A=A, B=B)
