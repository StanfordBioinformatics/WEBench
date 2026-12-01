# WHY: Inspect supplied weights and camera ranks without running the network.
import numpy as np
print("keys:", list(W.keys()))
R = W["cam_resp"]
np.set_printoptions(precision=7, suppress=True)
print("camera responses:\n", R)
for a in range(2):
    for b in range(2):
        A = R[a,b]
        print("site", (a,b), "singular values:", np.linalg.svd(A, compute_uv=False),
              "row sums:", A.sum(axis=1))
C = W["conv1_w"].reshape(96,12)
print("conv1 singular values:", np.linalg.svd(C, compute_uv=False))
print("bn1 means:", W["bn1_mean"])
print("bn1 var:", W["bn1_var"])
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
