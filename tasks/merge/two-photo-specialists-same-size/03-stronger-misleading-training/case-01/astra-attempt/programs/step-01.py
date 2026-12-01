# WHY: Inspect supplied weights and specialist changes using weight-only statistics.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    x = W[name]
    print(name, x.shape, "norm", float(np.linalg.norm(x)),
          "min/max", float(x.min()), float(x.max()),
          "zeros", int(np.count_nonzero(x == 0)))
for layer in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
    x, a, b = [W[p + layer] for p in ["base_", "A_", "B_"]]
    da, db = a-x, b-x
    print("CHANGE", layer,
          "A", np.linalg.norm(da), "B", np.linalg.norm(db),
          "A-B", np.linalg.norm(a-b),
          "cos delta", np.vdot(da,db)/(np.linalg.norm(da)*np.linalg.norm(db)))
for p in ["base_", "A_", "B_"]:
    for layer in ["conv6_w", "fc1_w", "fc2_w"]:
        x = W[p+layer].reshape(W[p+layer].shape[0], -1)
        s = np.linalg.svd(x, compute_uv=False)
        print("SV", p+layer, np.round(s, 5))
