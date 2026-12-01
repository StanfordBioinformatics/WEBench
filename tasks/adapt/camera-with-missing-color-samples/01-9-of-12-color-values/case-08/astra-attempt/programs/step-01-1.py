# WHY: Inspect supplied weights and camera ranks; this does not run the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b],compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A,compute_uv=False))
print("bn1 mean range", np.min(W["bn1_mean"]),np.max(W["bn1_mean"]))
print("bn1 var range", np.min(W["bn1_var"]),np.max(W["bn1_var"]))
print("bn1 mean", W["bn1_mean"])
print("bn1 var", W["bn1_var"])
print("weight keys:", list(W))
