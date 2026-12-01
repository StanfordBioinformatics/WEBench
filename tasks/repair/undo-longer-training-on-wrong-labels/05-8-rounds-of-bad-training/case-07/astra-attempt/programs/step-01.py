# WHY: Inspect supplied head weights and their singular geometry to identify weight-only repair mechanisms.
import numpy as np
print("names", list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = W[k]
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
    if a.ndim == 2:
        print("singular values", np.round(np.linalg.svd(a, compute_uv=False), 5))
print("fc1_b", W["fc1_b"])
print("fc2_b", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row norms", np.linalg.norm(W["fc2_w"],axis=1))
print("mislabels\n",W["mislabel_matrix"])
np.savez("/work/source_weights.npz", **{k:np.array(v) for k,v in W.items()})
