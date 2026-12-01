# WHY: Inspect only supplied weights and camera matrices to design an analytic mosaic inverse.
import numpy as np
print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b], compute_uv=False),
              "row sums", C[a,b].sum(axis=1))
print("Stacked camera singular values", np.linalg.svd(C.reshape(12,3), compute_uv=False))
for name in ["conv1_w", "bn1_g", "bn1_b", "bn1_mean", "bn1_var", "conv2_w"]:
    v=np.asarray(W[name])
    print(name, "range", (v.min(),v.max()), "mean/std", (v.mean(),v.std()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
