# WHY: Inspect weight shapes, scales, sparsity, and specialist changes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", round(float(np.linalg.norm(a)), 5),
          "range", (round(float(a.min()), 5), round(float(a.max()), 5)),
          "zero%", round(float(np.mean(a == 0) * 100), 2))
for s in ["A", "B"]:
    for name in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
        a, b = W[s+"_"+name], W["base_"+name]
        print(s, name, "delta/base", np.linalg.norm(a-b)/np.linalg.norm(b),
              "cos", np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
