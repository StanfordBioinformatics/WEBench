# WHY: Inspect supplied camera matrices and weight-only statistics to design an analytic first-layer transformation.
import numpy as np
print("Array names:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b], compute_uv=False))
print("Stacked camera singular values:", np.linalg.svd(C.reshape(12,3), compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 norm:", np.linalg.norm(K))
for name in ("bn1_g","bn1_b","bn1_mean","bn1_var"):
    x = np.asarray(W[name])
    print(name, "min/median/max:", np.min(x), np.median(x), np.max(x))
print("Spatial mode energies (DC, horizontal, vertical, diagonal):")
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
modes = np.einsum("ocs,ms->ocm",K.reshape(96,3,4),H)
print(np.sum(modes**2,axis=(0,1)))
