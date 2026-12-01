# WHY: Measure head weights and mislabel groups without evaluating the network.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "mean/std/min/max", a.mean(), a.std(), a.min(), a.max())
    if a.ndim == 1 or name == "mislabel_matrix":
        print(a)
a = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_w"])
print("fc1 row means:", a.mean(1))
print("fc1 row std:", a.std(1))
print("fc1 singular values:", np.linalg.svd(a, compute_uv=False))
print("fc1 centered singular values:", np.linalg.svd(a-a.mean(1,keepdims=True), compute_uv=False))
print("fc2 row means:", b.mean(1))
print("fc2 row std:", b.std(1))
print("fc2 singular values:", np.linalg.svd(b, compute_uv=False))
print("fc2 centered singular values:", np.linalg.svd(b-b.mean(1,keepdims=True), compute_uv=False))
np.savez("/work/original_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
