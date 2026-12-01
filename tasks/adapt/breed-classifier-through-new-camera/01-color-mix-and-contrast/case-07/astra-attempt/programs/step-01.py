# WHY: Inspect the camera's channel map and numerical conditioning using only supplied weights.
import numpy as np
print("Arrays:", list(W.keys()))
M = np.asarray(W["cam_mix"], dtype=np.float64)
gain = float(np.asarray(W["cam_gain"]).reshape(-1)[0])
A = gain * M
print("cam_mix:\n", M)
print("cam_gain:", gain)
print("Camera singular values:", np.linalg.svd(A, compute_uv=False))
print("Camera condition number:", np.linalg.cond(A))
print("Largest source conv1 weight:", np.max(np.abs(W["conv1_w"])))
