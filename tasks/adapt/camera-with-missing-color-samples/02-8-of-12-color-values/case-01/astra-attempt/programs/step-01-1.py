# WHY: Inspect the supplied camera matrices and weight statistics to design
# a weights-only, analytic camera compensation.
import numpy as np
print("Keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("Site", (a,b), "singular values:", np.linalg.svd(R[a,b], compute_uv=False))
print("Stacked colour singular values:",
      np.linalg.svd(R.reshape(12,3), compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 norm:", np.linalg.norm(K))
print("conv1 channel Gram:\n", np.einsum("ocij,odij->cd", K, K))
print("conv1 spatial Gram:\n", np.einsum("ocs,oct->st", K.reshape(96,3,4), K.reshape(96,3,4)))
for n in range(1,7):
    print("BN", n,
          "mean range", (W[f"bn{n}_mean"].min(), W[f"bn{n}_mean"].max()),
          "var range", (W[f"bn{n}_var"].min(), W[f"bn{n}_var"].max()))
