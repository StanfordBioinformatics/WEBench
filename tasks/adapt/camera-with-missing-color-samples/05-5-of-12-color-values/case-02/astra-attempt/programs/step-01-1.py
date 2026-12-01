# WHY: Inspect supplied camera and weight statistics to design a weight-only adaptation.
import numpy as np
print("Camera responses:")
print(W["cam_resp"])
R = W["cam_resp"]
A = np.stack([R[a,b,k] for a in range(2) for b in range(2) for k in range(3) if np.linalg.norm(R[a,b,k]) > 0])
print("Nonzero filters:", A)
print("Singular values of stacked color responses:", np.linalg.svd(A, compute_uv=False))
for name in ["conv1_w", "bn1_g", "bn1_b", "bn1_mean", "bn1_var", "conv2_w"]:
    x = W[name]
    print(name, "shape", x.shape, "range", (x.min(), x.max()), "norm", np.linalg.norm(x))
np.savez("/work/source_weights.npz", **{k: np.array(v) for k,v in W.items()})
