# WHY: Inspect the supplied camera parameters and assess whether its linear transform is invertible.
import numpy as np

print("Arrays:", list(W.keys()))
mix = np.asarray(W["cam_mix"], dtype=np.float64)
gain = float(np.asarray(W["cam_gain"]).reshape(-1)[0])
A = gain * mix
print("cam_mix:\n", mix)
print("cam_gain:", gain)
print("Camera singular values:", np.linalg.svd(A, compute_uv=False))
print("Camera condition number:", np.linalg.cond(A))
print("Source conv1 maximum magnitude:", np.max(np.abs(W["conv1_w"])))
