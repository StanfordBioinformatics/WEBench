# WHY: Inspect the supplied camera and weight statistics to design an analytic input correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Camera responses:")
print(W["cam_resp"])
print("Camera site singular values:")
A = []
for a in range(2):
    for b in range(2):
        C = W["cam_resp"][a,b]
        print((a,b), np.linalg.svd(C, compute_uv=False))
        A.extend(C[np.linalg.norm(C, axis=1)>0])
A = np.array(A)
print("Active filters:", A)
print("Stacked singular values:", np.linalg.svd(A, compute_uv=False))
print("Stacked condition number:", np.linalg.cond(A))
for k in range(1,7):
    w = W[f"conv{k}_w"]
    print(f"conv{k}:", w.shape, "norm",np.linalg.norm(w),
          "BN g range", (W[f"bn{k}_g"].min(),W[f"bn{k}_g"].max()),
          "BN var range", (W[f"bn{k}_var"].min(),W[f"bn{k}_var"].max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
