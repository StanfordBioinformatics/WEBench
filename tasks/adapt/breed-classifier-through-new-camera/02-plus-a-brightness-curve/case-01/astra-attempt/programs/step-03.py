# WHY: Construct weights from the camera-only analytic inverse approximation.
# No network outputs, activations, examples, or scores are used to choose weights.
import numpy as np
from scipy.integrate import quad

D = np.load("/work/source_arrays.npz")
A = np.load("/work/camera_analysis.npz")
names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
out = {k: np.array(D[k], dtype=np.float64, copy=True) for k in names}
M = A["M"]
coeff = A["moment"]
B = np.linalg.solve(M, np.diag(coeff[:, 0]))
c = np.linalg.solve(M, coeff[:, 1])

out["conv1_w"] = np.einsum("oihw,ij->ojhw", D["conv1_w"], B)
out["conv1_b"] = D["conv1_b"] + np.einsum("oihw,i->o", D["conv1_w"], c)
out = {k: np.asarray(v, dtype=np.float64) for k,v in out.items()}
for k, v in out.items():
    assert v.shape == D[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
for k in names[2:]:
    assert np.array_equal(out[k], D[k])
np.savez("/work/answer.npz", **out)

# Camera-equation diagnostic only: continuous neutral illumination, not network inference.
gamma = D["cam_gamma"]
rows = M.sum(axis=1)
def reconstruction_error(q):
    u = 0.5 + rows*(q-0.5)
    camera_standardized = 2*(2*u)**gamma - 2
    reconstructed = 0.5 + (B @ camera_standardized + c)/4
    return reconstructed - q

rms = np.array([
    np.sqrt(quad(lambda q: reconstruction_error(q)[j]**2,
                 0, 1, epsabs=1e-13)[0])
    for j in range(3)
])
print("Saved /work/answer.npz")
print("Camera-only RGB RMS error for uniform neutral illumination:", rms)
print("conv1 weight max magnitude:", np.max(np.abs(out["conv1_w"])))
print("conv1 bias changes:", out["conv1_b"]-D["conv1_b"])
print("All 15 later arrays unchanged.")
print("The affine fold is exact away from padding; a constant-offset boundary discrepancy remains.")
