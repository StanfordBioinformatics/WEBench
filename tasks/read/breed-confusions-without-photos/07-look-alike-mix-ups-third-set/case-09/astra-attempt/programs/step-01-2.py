# WHY: Inspect supplied weight statistics and class-head relationships without evaluating any inputs.
import numpy as np, os
print("W type", type(W))
print("Files", os.listdir("/work"))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", np.round([a.min(), a.max()], 4),
          "mean/std", np.round([a.mean(), a.std()], 5))
v = np.asarray(W["fc2_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 bias", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(v, axis=1))
print("fc2 row cosines", v @ v.T / np.outer(np.linalg.norm(v,axis=1), np.linalg.norm(v,axis=1)))
c = v - v.mean(0)
print("fc2 centered row cosines", c @ c.T / np.outer(np.linalg.norm(c,axis=1), np.linalg.norm(c,axis=1)))
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False)[::8])
