# WHY: Inspect weight statistics and output-head relationships without evaluating the network.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
F = np.asarray(W["fc2_w"])
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 centered cosine:")
Fc = F-F.mean(axis=0)
print(np.round(Fc@Fc.T / np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)),3))
np.savez("/work/weight_summary.npz", fc2_cos=Fc@Fc.T/np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1)))
