# WHY: Construct an exact algebraic conversion, using box bounds to make
# the final 12 absolute-value units affine throughout the input domain.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
Sw = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

M = 0.5 * (A @ Sw)
k = 0.5 * (A @ b) + c
lower = np.sum(np.where(M >= 0.0, M * lo, M * hi), axis=1)
shift = np.maximum(0.0, -lower) + 1.0

V = np.vstack((Sw, M))
d = np.concatenate((b, shift))
C = np.hstack((0.5 * A, np.eye(12, dtype=np.float64)))
e = k - shift

tensors = {"V": V, "d": d, "C": C, "e": e}
expected = {"V": (140, 128), "d": (140,), "C": (12, 140), "e": (12,)}
for name, value in tensors.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e12

np.savez("/work/answer.npz", **tensors)
# Copy supplied inputs for subsequent testing through EXECUTE only.
np.save("/work/verification_inputs.npy",
        np.asarray(W["calibration"][:8], dtype=np.float64))

print("Minimum box lower bound for added units:", np.min(lower + shift))
print("Maximum absolute submitted entries:",
      {name: float(np.max(np.abs(value))) for name, value in tensors.items()})
print("Affine coefficient identity residual:",
      float(np.max(np.abs(C[:, 128:] @ V[128:] - M))))
print("Affine constant identity residual:",
      float(np.max(np.abs(e + C[:, 128:] @ d[128:] - k))))
print("Saved /work/answer.npz and 8 verification inputs.")
