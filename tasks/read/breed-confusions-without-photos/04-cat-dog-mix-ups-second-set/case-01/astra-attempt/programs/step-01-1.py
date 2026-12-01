# WHY: Inspect the supplied weights and label-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
vc = v-v.mean(axis=0, keepdims=True)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("fc2 bias:", b)
print("fc2 row norms:", np.linalg.norm(v,axis=1))
print("fc2 centered cosine:")
print(vc@vc.T/np.outer(np.linalg.norm(vc,axis=1),np.linalg.norm(vc,axis=1)))
print("fc2 raw gram:")
print(v@v.T)
