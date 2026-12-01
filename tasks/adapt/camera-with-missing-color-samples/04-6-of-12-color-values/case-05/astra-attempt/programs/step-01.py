# WHY: Inspect the supplied camera and weight statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=130)
print("camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b],compute_uv=False))
A = np.asarray(W["conv1_w"])
print("conv1 mean/std:", A.mean(), A.std())
print("conv1 color Gram:\n", np.einsum("ocij,odij->cd",A,A))
print("conv1 phase Gram:\n", np.einsum("ocs,oct->st",A.reshape(96,3,4),A.reshape(96,3,4)))
for i in range(1,7):
    print("bn",i, "gamma range", (W[f"bn{i}_g"].min(),W[f"bn{i}_g"].max()),
          "mean range", (W[f"bn{i}_mean"].min(),W[f"bn{i}_mean"].max()),
          "var median", np.median(W[f"bn{i}_var"]))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
