# WHY: Inspect camera responses and weight statistics to design an analytic mosaic correction.
import numpy as np
print("keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("cam_resp:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b], compute_uv=False))
R = C.reshape(-1,3)
R = R[np.linalg.norm(R,axis=1)>0]
print("active filters:\n",R)
print("combined singular values:", np.linalg.svd(R, compute_uv=False))
w = np.asarray(W["conv1_w"])
print("conv1 overall norm:", np.linalg.norm(w))
print("conv1 site norms:",np.sqrt((w*w).sum(axis=(0,1))))
print("conv1 colour Gram:\n",np.einsum("ocij,odij->cd",w,w))
for k in range(1,7):
    print("bn",k, "mean range:", np.min(W[f"bn{k}_mean"]),np.max(W[f"bn{k}_mean"]),
          "var range:",np.min(W[f"bn{k}_var"]),np.max(W[f"bn{k}_var"]))
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
