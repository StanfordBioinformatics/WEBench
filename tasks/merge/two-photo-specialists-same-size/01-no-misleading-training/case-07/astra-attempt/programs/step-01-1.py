# WHY: Inspect weight magnitudes, sparsity, and changes from BASE to identify a weight-only merge mechanism.
import numpy as np
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)), 6),
          "max", round(float(np.max(np.abs(a))), 6),
          "zero%", round(float(np.mean(a == 0)*100), 3),
          "<1e-4%", round(float(np.mean(np.abs(a)<1e-4)*100), 3))
for p in ["A", "B"]:
    for k in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
        a, b = W[p+"_"+k], W["base_"+k]
        d = a-b
        print("delta",p,k,"norm",float(np.linalg.norm(d)),
              "relative",float(np.linalg.norm(d)/np.linalg.norm(b)),
              "cos",float(np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)))
