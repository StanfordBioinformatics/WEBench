# WHY: Inspect supplied weights, singular spectra, and class-row geometry using weights only.
import numpy as np
from pathlib import Path
print("arrays", list(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std", float(a.mean()), float(a.std()), "min/max", float(a.min()), float(a.max()))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc1 spectrum", np.linalg.svd(A,compute_uv=False))
print("fc2 spectrum", np.linalg.svd(B,compute_uv=False))
print("fc2 row norms", np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 bias", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
C=W["fc2_w"]
print("fc2 row gram\n",C@C.T)
print("fc1 bias", W["fc1_b"])
print("fc1 row norms",np.linalg.norm(W["fc1_w"],axis=1))
