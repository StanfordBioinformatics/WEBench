# WHY: Inspect supplied camera matrices and weight statistics to design an analytic first-layer adaptation.
import numpy as np
print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("site", (a,b), "rank", np.linalg.matrix_rank(M),
              "singular values", np.linalg.svd(M, compute_uv=False),
              "row sums", M.sum(1))
F = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(F,compute_uv=False))
print("conv1 channel RMS:", np.sqrt((np.asarray(W["conv1_w"])**2).mean((0,2,3))))
for k in range(1,7):
    print("BN", k, "mean range", np.min(W[f"bn{k}_mean"]), np.max(W[f"bn{k}_mean"]),
          "variance range", np.min(W[f"bn{k}_var"]), np.max(W[f"bn{k}_var"]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
