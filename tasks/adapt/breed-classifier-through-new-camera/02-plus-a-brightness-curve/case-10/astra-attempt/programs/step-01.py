# WHY: Inspect the supplied camera and weight statistics to design a weight-only camera correction.
import numpy as np
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b"):
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"])
print("A:", A)
print("inverse A:", np.linalg.inv(A))
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("u bounds:", np.column_stack((0.5-0.5*A.sum(axis=1), 0.5+0.5*A.sum(axis=1))))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
