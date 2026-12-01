# WHY: Inspect supplied weight tensors and compare specialist changes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    v = W[name]
    print(name, v.shape, "norm", round(float(np.linalg.norm(v)), 6),
          "range", (round(float(v.min()),6), round(float(v.max()),6)))
for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
    v0 = W["base_"+layer]
    va, vb = W["A_"+layer], W["B_"+layer]
    print("DELTA", layer, "A-base",np.linalg.norm(va-v0),
          "B-base",np.linalg.norm(vb-v0), "A-B",np.linalg.norm(va-vb))
