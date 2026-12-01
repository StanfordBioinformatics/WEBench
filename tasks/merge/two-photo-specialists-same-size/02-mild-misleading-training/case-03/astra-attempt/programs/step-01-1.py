# WHY: Inspect the supplied weights and quantify specialist changes without running a network.
import numpy as np
import os
print("Weight keys:", sorted(W.keys()))
for key in W:
    a = W[key]
    print(key, a.shape, "norm", float(np.linalg.norm(a)),
          "minmax", (float(a.min()), float(a.max())),
          "zeros", float(np.mean(a == 0)))
for layer in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
    base = W["base_" + layer]
    a, b = W["A_" + layer], W["B_" + layer]
    da, db = a-base, b-base
    print("CHANGE", layer, "A", np.linalg.norm(da), "B", np.linalg.norm(db),
          "A-B", np.linalg.norm(a-b), "delta cosine",
          np.vdot(da, db)/(np.linalg.norm(da)*np.linalg.norm(db)))
print("work files", os.listdir("/work"))
