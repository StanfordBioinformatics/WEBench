# WHY: Inspect supplied weight statistics, especially the final-layer geometry, to design a weight-only class merge.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
v=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",b)
print("row norms",np.linalg.norm(v,axis=1))
print("fc2 row means",v.mean(axis=1))
print("column means range",np.min(v.mean(axis=0)),np.max(v.mean(axis=0)))
print("singular values",np.linalg.svd(v,compute_uv=False))
print("fc1 biases",np.asarray(W["fc1_b"]))
print("fc2 matrix",v)
