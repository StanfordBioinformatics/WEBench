# WHY: Inspect camera matrices and weight-only statistics to design an analytic first-layer adaptation.
import numpy as np
print("Arrays:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        print("Site", (a,b), "singular values", np.linalg.svd(R[a,b], compute_uv=False),
              "rank", np.linalg.matrix_rank(R[a,b]))
C = np.asarray(W["conv1_w"])
print("conv1 norm", np.linalg.norm(C), "per spatial site", np.sqrt(np.sum(C*C,axis=(0,1))))
for k in range(1,7):
    print("BN",k, "gamma range", (W[f"bn{k}_g"].min(),W[f"bn{k}_g"].max()),
          "mean range", (W[f"bn{k}_mean"].min(),W[f"bn{k}_mean"].max()),
          "variance range", (W[f"bn{k}_var"].min(),W[f"bn{k}_var"].max()))
