# WHY: Inspect the supplied camera's invertibility using only its parameter arrays.
import numpy as np

A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
print("cam_mix:\n", W["cam_mix"])
print("cam_gain:", W["cam_gain"])
print("A:\n", A)
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("condition number:", np.linalg.cond(A))
print("source conv1 maximum magnitude:", np.max(np.abs(W["conv1_w"])))
