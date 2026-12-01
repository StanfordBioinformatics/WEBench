# WHY: Inspect the supplied camera and weight tensors without running the network.
import numpy as np
print("Keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("Site", a, b, "singular values:", np.linalg.svd(C[a,b], compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
print("conv1 spatial mean energy fraction:",
      np.sum(np.asarray(W["conv1_w"]).mean((2,3),keepdims=True)**2)*4 / np.sum(A*A))
for k in range(1,7):
    print("bn", k,
          "gamma range", (W[f"bn{k}_g"].min(), W[f"bn{k}_g"].max()),
          "var quantiles", np.quantile(W[f"bn{k}_var"], [0,.25,.5,.75,1]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
