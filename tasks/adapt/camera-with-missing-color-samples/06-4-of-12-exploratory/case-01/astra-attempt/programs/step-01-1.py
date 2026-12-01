# WHY: Inspect supplied weights and camera geometry to design a weight-only mosaic correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera responses:\n", W["cam_resp"])
A = W["cam_resp"].reshape(4,3,3)
for s in range(4):
    print("Site", s, "singular values", np.linalg.svd(A[s], compute_uv=False))
M = A.reshape(12,3)
print("Stacked singular values", np.linalg.svd(M,compute_uv=False))
C = W["conv1_w"]
print("conv1 norms per colour:", np.sqrt(np.sum(C**2,axis=(0,2,3))))
print("conv1 spatial mean energy fraction:", np.sum(C.mean(axis=(2,3), keepdims=True)**2)*4/np.sum(C**2))
print("bn1 mean / var ranges:", np.min(W["bn1_mean"]), np.max(W["bn1_mean"]), np.min(W["bn1_var"]), np.max(W["bn1_var"]))
print("bn1 g range", np.min(W["bn1_g"]), np.max(W["bn1_g"]))
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
print("Saved read-only source copies for weight analysis.")
