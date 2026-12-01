# WHY: Inspect the supplied camera matrix to determine whether exact channel inversion is possible; no network is run.
import numpy as np

A = float(W["cam_gain"][0]) * np.asarray(W["cam_mix"], dtype=np.float64)
s = np.linalg.svd(A, compute_uv=False)
print("Camera arrays:", sorted(k for k in W if k.startswith("cam_")))
print("A =", A)
print("Singular values:", s)
print("Condition number:", np.linalg.cond(A))
print("Source conv1 maximum magnitude:", np.max(np.abs(W["conv1_w"])))
