# WHY: Inspect supplied weights for the row-constant fault and weight-only correction.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("keys", list(W.keys()))
for n in W:
    a = np.asarray(W[n])
    print(n, a.shape, "mean/std", float(a.mean()), float(a.std()),
          "min/max", float(a.min()), float(a.max()))
for n in ["fc1_w", "fc2_w"]:
    a = np.asarray(W[n])
    m = a.mean(1)
    c = a - m[:, None]
    print("\n", n)
    print("row means", m)
    print("row std", c.std(1))
    print("singular values", np.linalg.svd(a, compute_uv=False)[:25])
    print("centered singular values", np.linalg.svd(c, compute_uv=False)[:25])
print("fc1_b", W["fc1_b"])
print("fc2_b", W["fc2_b"])
print("mislabel_matrix", W["mislabel_matrix"])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
