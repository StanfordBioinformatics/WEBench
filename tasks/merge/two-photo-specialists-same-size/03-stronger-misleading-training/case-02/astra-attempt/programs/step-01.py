# WHY: Inspect only supplied weight arrays, their norms, and specialist changes; no network is evaluated.
import numpy as np
print(type(W))
for k in W:
    v = W[k]
    print(k, v.shape, "norm", float(np.linalg.norm(v)), "range", float(v.min()), float(v.max()))
for part in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    v0 = W["base_"+part]
    va = W["A_"+part]
    vb = W["B_"+part]
    print("DIFF", part, "A/base", np.linalg.norm(va-v0), "B/base", np.linalg.norm(vb-v0),
          "A/B", np.linalg.norm(va-vb))
