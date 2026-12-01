# WHY: Inspect the supplied camera's invertibility and numerical conditioning; no network is run.
import numpy as np

mix = np.asarray(W["cam_mix"], dtype=np.float64)
gain = float(np.asarray(W["cam_gain"])[0])
A = gain * mix
print("cam_mix:\n", mix)
print("cam_gain:", gain)
print("camera matrix:\n", A)
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("condition number:", np.linalg.cond(A))
print("source conv1 maximum magnitude:", np.max(np.abs(W["conv1_w"])))
