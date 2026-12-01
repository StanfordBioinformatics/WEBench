# WHY: Inspect camera ranks and source-weight scales to design an analytic camera compensation.
import numpy as np
print("keys", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(R[a,b], compute_uv=False))
C = np.asarray(W["conv1_w"])
print("conv1 norm", np.linalg.norm(C), "max", np.max(np.abs(C)))
for i in range(1,7):
    print("bn", i, "mean norm", np.linalg.norm(W[f"bn{i}_mean"]),
          "var range", (np.min(W[f"bn{i}_var"]), np.max(W[f"bn{i}_var"])),
          "gamma range", (np.min(W[f"bn{i}_g"]), np.max(W[f"bn{i}_g"])))
print("conv1 spatial sums norm", np.linalg.norm(C.sum(axis=(2,3))))
print("conv1 color sums norm", np.linalg.norm(C.sum(axis=1)))
