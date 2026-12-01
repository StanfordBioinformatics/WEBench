# WHY: Inspect supplied weight statistics and specialist changes to identify a weight-only merge design.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)),6),
          "range", (float(a.min()),float(a.max())),
          "zeros", round(float(np.mean(a==0)),4))
for layer in ("conv6_w","conv6_b","fc1_w","fc1_b"):
    b = W["base_"+layer]
    a = W["A_"+layer]
    c = W["B_"+layer]
    print("DIFF",layer,
          "A-base",np.linalg.norm(a-b),
          "B-base",np.linalg.norm(c-b),
          "A-B",np.linalg.norm(a-c))
