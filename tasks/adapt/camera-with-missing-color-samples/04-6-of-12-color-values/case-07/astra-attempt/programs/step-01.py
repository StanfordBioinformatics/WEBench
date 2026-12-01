# WHY: Inspect supplied weights and camera geometry; no network is evaluated.
import numpy as np
print("Arrays:", list(W.keys()))
R = np.array(W["cam_resp"])
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "rank", np.linalg.matrix_rank(R[a,b]),
              "singular values", np.linalg.svd(R[a,b],compute_uv=False))
C = np.array(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(C,compute_uv=False))
for k in range(1,7):
    print("BN",k, "gamma range", (W[f"bn{k}_g"].min(), W[f"bn{k}_g"].max()),
          "mean range", (W[f"bn{k}_mean"].min(),W[f"bn{k}_mean"].max()),
          "var quantiles", np.quantile(W[f"bn{k}_var"], [0,.1,.5,.9,1]))
print("conv1 norms per offset:", np.linalg.norm(np.array(W["conv1_w"]),axis=(0,1)))
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
