# WHY: Inspect the supplied camera and weight statistics to design an analytic input transformation.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 channel energies:", np.sum(K*K, axis=(0,2,3)))
print("conv1 spatial means RMS:", np.sqrt(np.mean(np.mean(K, axis=(2,3))**2)))
print("conv1 total RMS:", np.sqrt(np.mean(K*K)))
print("bn1 variance range:", np.min(W["bn1_var"]), np.median(W["bn1_var"]), np.max(W["bn1_var"]))
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
