# WHY: Inspect supplied weight arrays and summarize the source head without running a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "norm", np.linalg.norm(a), "min/max", (a.min(), a.max()))
    if name.endswith("_w"):
        print("row means:", a.mean(axis=1))
    else:
        print(a)
