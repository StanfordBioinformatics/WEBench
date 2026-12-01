# WHY: Inspect camera responses and weight statistics for an analytic mosaic correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Camera responses:")
print(W["cam_resp"])
A = []
for a in range(2):
    for b in range(2):
        C = W["cam_resp"][a,b]
        A.extend(C[np.linalg.norm(C, axis=1)>0])
A = np.array(A)
print("Active filters:", A)
print("Stacked singular values:", np.linalg.svd(A, compute_uv=False))
print("Stacked condition number:", np.linalg.cond(A))
for k in range(1,7):
    print(f"conv{k}: norm", np.linalg.norm(W[f"conv{k}_w"]),
          "BN g range", (W[f"bn{k}_g"].min(), W[f"bn{k}_g"].max()),
          "BN var range", (W[f"bn{k}_var"].min(), W[f"bn{k}_var"].max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
