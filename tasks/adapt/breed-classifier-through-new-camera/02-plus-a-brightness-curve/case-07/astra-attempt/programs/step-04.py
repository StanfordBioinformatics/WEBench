# WHY: Construct the network by algebraically folding an analytic affine camera inverse into conv1.
import numpy as np
s = np.load("/work/source_arrays.npz")
a = np.load("/work/camera_analysis.npz")
centres = np.load("/work/camera_centres.npz")

names = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b",
    "conv3_w", "conv3_b", "conv4_w", "conv4_b",
    "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
out = {k: np.array(s[k], dtype=np.float64, copy=True) for k in names}
A = a["A"]
D = np.diag(a["minimax_d"])
e = centres["mean_zero_e"]
B = np.linalg.solve(A, D)
c = np.linalg.solve(A, e)

# Geometry only: average valid-support fraction of each kernel position,
# for 64x64 input, stride 2, kernel 3x5, padding (1,2).
centers = 2*np.arange(32)
row_valid = np.array([
    np.mean((centers + k - 1 >= 0) & (centers + k - 1 < 64))
    for k in range(3)
])
col_valid = np.array([
    np.mean((centers + k - 2 >= 0) & (centers + k - 2 < 64))
    for k in range(5)
])
support = row_valid[:, None] * col_valid[None, :]

w = np.asarray(s["conv1_w"])
out["conv1_w"] = np.einsum("ockl,ci->oikl", w, B)
bias_shift = np.einsum("ockl,c,kl->o", w, c, support)
out["conv1_b"] = np.asarray(s["conv1_b"]) + bias_shift

for k in names:
    out[k] = np.asarray(out[k], dtype=np.float64)
    assert out[k].shape == s[k].shape
    assert np.isfinite(out[k]).all()
    assert np.max(np.abs(out[k])) <= 1e6
for k in names[2:]:
    assert np.array_equal(out[k], s[k])

np.savez("/work/answer.npz", **out)
np.savez("/work/construction_details.npz",
         inverse_matrix=B, inverse_offset=c, support_fraction=support,
         bias_shift=bias_shift)
print("Construction C1 saved: /work/answer.npz")
print("Inverse matrix:\n", B)
print("Inverse offset:", c)
print("Algebra residuals:",
      np.max(np.abs(A @ B - D)), np.max(np.abs(A @ c - e)))
print("Bias-shift range:", bias_shift.min(), bias_shift.max())
print("Padding correction norm:",
      np.linalg.norm(bias_shift - np.einsum("ockl,c->o", w, c)))
print("Maximum submitted magnitude:",
      max(float(np.max(np.abs(v))) for v in out.values()))
print("All 15 arrays after conv1 are unchanged.")
