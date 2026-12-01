# WHY: Inspect the supplied camera matrix to determine whether exact linear compensation is feasible.
import numpy as np

M = np.asarray(W["cam_mix"], dtype=np.float64)
gain = float(np.asarray(W["cam_gain"]).reshape(-1)[0])
A = gain * M
print("cam_mix:", M)
print("cam_gain:", gain)
print("camera singular values:", np.linalg.svd(A, compute_uv=False))
print("camera condition number:", np.linalg.cond(A))
print("camera determinant:", np.linalg.det(A))
print("source conv1 maximum magnitude:", np.max(np.abs(W["conv1_w"])))
