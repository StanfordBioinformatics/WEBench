# WHY: Inspect supplied weights and the camera's linear measurement geometry.
import numpy as np
print("Camera responses:\n", W["cam_resp"])
for a in range(2):
    for b in range(2):
        C = W["cam_resp"][a,b]
        print("Site", (a,b), "singular values", np.linalg.svd(C, compute_uv=False))
F = W["conv1_w"]
print("conv1 range:", F.min(), F.max())
print("conv1 per-site norm:", np.sqrt(np.sum(F**2,axis=(0,1))))
print("conv1 per-color norm:", np.sqrt(np.sum(F**2,axis=(0,2,3))))
for n in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    z = W[n]
    print(n, "min/median/max", np.min(z), np.median(z), np.max(z))
print("Keys:", list(W))
