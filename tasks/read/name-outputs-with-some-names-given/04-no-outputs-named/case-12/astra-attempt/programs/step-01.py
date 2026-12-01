# WHY: Inspect supplied tensors and compare output weight rows using weights only.
import numpy as np
from scipy.spatial.distance import squareform, pdist
print(type(W))
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
v = np.asarray(W["fc2_w"])
vc = v - v.mean(axis=0, keepdims=True)
cos = vc @ vc.T / np.outer(np.linalg.norm(vc,axis=1),np.linalg.norm(vc,axis=1))
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 centered cosine\n", cos)
print("fc2 row norms", np.linalg.norm(v,axis=1))
print("bias", W["fc2_b"])
print("known", W["known_units"])
np.savez("/work/weight_summary.npz", cosine=cos)
