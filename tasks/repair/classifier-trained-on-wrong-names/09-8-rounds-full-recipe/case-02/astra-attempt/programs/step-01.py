# WHY: Inspect only supplied weight tensors to quantify row offsets and identify the relabelled groups.
import numpy as np
print("Arrays:", list(W.keys()))
M = np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:\n", M)
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, "shape", a.shape, "mean", a.mean(), "std", a.std(),
          "min", a.min(), "max", a.max())
    if a.ndim == 2:
        print("row means:", np.round(a.mean(axis=1), 6))
        print("singular values:", np.round(np.linalg.svd(a, compute_uv=False)[:16], 6))
    else:
        print("values:", np.round(a, 6))
