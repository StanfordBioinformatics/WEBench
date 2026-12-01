# WHY: Inspect supplied weight statistics and singular spectra to identify head-only corruption structure.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "norm", np.linalg.norm(a), "mean", a.mean(), "std", a.std(),
          "minmax", (a.min(), a.max()))
A=np.column_stack((W["fc1_w"], W["fc1_b"]))
B=np.column_stack((W["fc2_w"], W["fc2_b"]))
print("fc1 singular", np.linalg.svd(A,compute_uv=False)[:40])
print("fc2 singular", np.linalg.svd(B,compute_uv=False))
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc1 biases", W["fc1_b"])
print("mislabel",W["mislabel_matrix"])
