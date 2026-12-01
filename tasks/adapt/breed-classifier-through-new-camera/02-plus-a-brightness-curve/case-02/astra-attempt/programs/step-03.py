# WHY: Construct weights analytically from the camera equations; no examples, network outputs, or behavioral fitting are used.
import numpy as np

D = np.load("/work/source_arrays.npz")
names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
out = {k: np.array(D[k], dtype=np.float64, copy=True) for k in names}

A = D["cam_gain"][0] * D["cam_mix"]
gamma = D["cam_gamma"]
radius = A.sum(axis=1)

# In standardized coordinates:
# x_camera = 2 * ((1 + (A @ x_photo)/2)**gamma - 1).
# Thus f(t) = 2 * ((1+t/2)**(1/gamma) - 1) inverts the response.
lo = 2 * ((1-radius)**gamma - 1)
hi = 2 * ((1+radius)**gamma - 1)

# For a convex scalar curve, the minimax affine approximation is its
# endpoint secant shifted down by half its maximum gap above the curve.
slope = 4 * radius / (hi-lo)
secant_intercept = -2*radius - slope*lo
critical = 2 * ((slope*gamma)**(gamma/(1-gamma)) - 1)
fcritical = 2 * ((1+critical/2)**(1/gamma) - 1)
gap = slope*critical + secant_intercept - fcritical
intercept = secant_intercept - gap/2

inverse_A = np.linalg.inv(A)
L = inverse_A @ np.diag(slope)
offset = inverse_A @ intercept

out["conv1_w"] = np.einsum("ochw,cd->odhw", D["conv1_w"], L)
out["conv1_b"] = D["conv1_b"] + np.einsum("ochw,c->o", D["conv1_w"], offset)

for k, v in out.items():
    assert v.dtype == np.float64 and v.shape == D[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
np.savez("/work/answer.npz", **out)

# These are camera-equation error bounds, not network accuracy measurements.
scalar_error = gap/2
rgb_pixel_error_bound = np.abs(inverse_A) @ scalar_error / 4
print("Inverse-response slopes:", slope)
print("Inverse-response intercepts:", intercept)
print("Folded input matrix:\n", L)
print("Folded input offset:", offset)
print("Scalar standardized inverse-response error bounds:", scalar_error)
print("Conservative per-RGB pixel error bounds:", rgb_pixel_error_bound)
print("Changed arrays:", [k for k in names if not np.array_equal(out[k], D[k])])
print("Saved /work/answer.npz; maximum weight magnitude:",
      max(np.max(np.abs(v)) for v in out.values()))
