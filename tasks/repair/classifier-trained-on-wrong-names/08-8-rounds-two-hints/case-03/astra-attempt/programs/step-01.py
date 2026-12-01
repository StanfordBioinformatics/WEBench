# WHY: Inspect weight-only statistics for the stated row-constant and shared-row damage.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
A = np.asarray(W["fc1_w"])
B = np.asarray(W["fc2_w"])
print("fc1 row mean quantiles:", np.quantile(A.mean(1), [0,.05,.25,.5,.75,.95,1]))
print("fc1 row centered norm quantiles:", np.quantile(np.linalg.norm(A-A.mean(1)[:,None], axis=1), [0,.05,.25,.5,.75,.95,1]))
print("fc1 singular values:", np.linalg.svd(A, compute_uv=False)[:30])
print("fc2: row mean, centered norm, bias")
print(np.column_stack([B.mean(1), np.linalg.norm(B-B.mean(1)[:,None], axis=1), W["fc2_b"]]))
print("mislabel matrix:\n", W["mislabel_matrix"])
print("fc2 row Gram:\n", B @ B.T)
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
