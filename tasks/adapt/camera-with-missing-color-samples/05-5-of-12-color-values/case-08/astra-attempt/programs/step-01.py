# WHY: Inspect the supplied camera and weight statistics; no network is evaluated.
import numpy as np
print("Camera responses:")
print(W["cam_resp"])
print("Ranks by site:", [[np.linalg.matrix_rank(W["cam_resp"][a,b]) for b in range(2)] for a in range(2)])
C = np.vstack([W["cam_resp"][a,b] for a in range(2) for b in range(2)])
print("Combined camera singular values:", np.linalg.svd(C, compute_uv=False))
A = W["conv1_w"].reshape(96,12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
for n in ["bn1_mean","bn1_var","bn1_g","bn1_b"]:
    v = W[n]
    print(n, "min/max/mean:", v.min(), v.max(), v.mean())
print("Network tensors:", len(W))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
