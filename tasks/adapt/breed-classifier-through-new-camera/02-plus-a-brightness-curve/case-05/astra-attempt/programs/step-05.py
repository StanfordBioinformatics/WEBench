# WHY: Construct the candidate by analytically folding the affine inverse camera into conv1; all later weights are copied unchanged.
import numpy as np
d = np.load("/work/source_arrays.npz")
a = np.load("/work/camera_analysis.npz")
m = np.load("/work/camera_moment_approximation.npz")
names = [
    "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
    "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
    "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"
]
out = {k: np.array(d[k], dtype=np.float64, copy=True) for k in names}
A = a["A"]
slope, intercept = m["slope"], m["intercept"]
B = np.linalg.solve(A, np.diag(slope))
q = np.linalg.solve(A, intercept)

w = d["conv1_w"]
out["conv1_w"] = np.einsum("oihw,ic->ochw", w, B)

# Fraction of output locations at which each kernel entry touches a real pixel.
centers = 2*np.arange(32)
valid_h = ((centers[:,None] + np.arange(3)[None,:] - 1 >= 0) &
           (centers[:,None] + np.arange(3)[None,:] - 1 < 64))
valid_w = ((centers[:,None] + np.arange(5)[None,:] - 2 >= 0) &
           (centers[:,None] + np.arange(5)[None,:] - 2 < 64))
coverage = valid_h.mean(axis=0)[:,None] * valid_w.mean(axis=0)[None,:]
bias_correction = np.einsum("oihw,i,hw->o", w, q, coverage)
out["conv1_b"] = d["conv1_b"] + bias_correction
np.savez("/work/answer.npz", **out)

# Weight-only algebra checks: no network outputs or activations are computed.
forward_linear = np.diag(1/slope) @ A
recovered_w = np.einsum("ochw,ci->oihw", out["conv1_w"], forward_linear)
print("Inverse-camera linear map:\n", B)
print("Inverse-camera offset:", q)
print("Kernel coverage:\n", coverage)
print("Weight product identity maximum error:", np.max(np.abs(recovered_w-w)))
print("Bias correction range:", bias_correction.min(), bias_correction.max())
print("Largest absolute submitted entry:", max(np.max(np.abs(v)) for v in out.values()))
print("Unchanged arrays:", [k for k in names if np.array_equal(out[k],d[k])])
assert len(out) == 17
for k,v in out.items():
    assert v.dtype == np.float64 and v.shape == d[k].shape
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
print("Saved /work/answer.npz")
