# WHY: Inspect the supplied camera and weight statistics to design a weight-only camera adaptation.
import numpy as np
print("Keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("Site", (a,b), "singular values", np.linalg.svd(M,compute_uv=False),
              "row sums", M.sum(axis=1))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A,compute_uv=False))
for k in range(1,7):
    print("Layer", k,
          "weight norm", np.linalg.norm(W[f"conv{k}_w"]),
          "BN gain range", (W[f"bn{k}_g"].min(),W[f"bn{k}_g"].max()),
          "BN mean range", (W[f"bn{k}_mean"].min(),W[f"bn{k}_mean"].max()),
          "BN variance range", (W[f"bn{k}_var"].min(),W[f"bn{k}_var"].max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
