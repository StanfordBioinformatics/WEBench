# WHY: Inspect weight statistics and breed-row geometry to guide a weight-only output-layer design.
import numpy as np
print("W type:", type(W))
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std())
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 biases:", b)
print("row norms:", np.linalg.norm(A, axis=1))
Ac = A - A.mean(axis=0)
cat = A[:8].mean(axis=0)
dog = A[8:].mean(axis=0)
v = cat-dog
print("Centered row Gram:\n", Ac@Ac.T)
print("Centered singular values:", np.linalg.svd(Ac, compute_uv=False))
print("mean contrast norm:", np.linalg.norm(v))
print("row overlaps with mean contrast:", A@v)
print("centered row overlaps:", Ac@v)
print("mean biases:", b[:8].mean(), b[8:].mean())
print("fc1 bias:", W["fc1_b"])
print("fc1 row norms:", np.linalg.norm(W["fc1_w"], axis=1))
