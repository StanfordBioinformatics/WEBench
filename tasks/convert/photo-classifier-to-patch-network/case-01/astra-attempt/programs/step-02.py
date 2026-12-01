# WHY: Inspect source weight shapes, scales, biases, and spatial structure without running a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
    if k.endswith("_b") or k == "attn_q":
        print(" values:", np.round(a, 4))
    if a.ndim == 4:
        en = np.sum(a*a, axis=(0,1))
        print("spatial energy fractions:\n", np.round(en/en.sum(), 3))
np.savez("/work/source_weights.npz", **{k: np.array(W[k]) for k in W})
