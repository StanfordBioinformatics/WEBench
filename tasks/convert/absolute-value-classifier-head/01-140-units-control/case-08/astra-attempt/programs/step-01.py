# WHY: Convert the source algebraically, using box bounds to represent its
# linear term with 12 always-positive absolute-value units. No network is run.
import numpy as np
import os

os.makedirs("/work", exist_ok=True)
SW = np.asarray(W["src_W"], dtype=np.float64)
sb = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

B = 0.5 * (A @ SW)
k = c + 0.5 * (A @ sb)

# Exact real-arithmetic lower bounds for each row of B h on the full box.
lower_terms = np.where(B >= 0.0, B * lo[None, :], B * hi[None, :])
lower = np.sum(lower_terms, axis=1)
bound_scale = np.sum(
    np.abs(B) * np.maximum(np.abs(lo), np.abs(hi))[None, :], axis=1
)
margin = np.maximum(1.0, 1024 * np.finfo(np.float64).eps * bound_scale)
shift = -lower + margin

V = np.concatenate([SW, B], axis=0)
d = np.concatenate([sb, shift])
C = np.concatenate([0.5 * A, np.eye(12, dtype=np.float64)], axis=1)
e = k - shift

tensors = {"V": V, "d": d, "C": C, "e": e}
expected = {"V": (140, 128), "d": (140,), "C": (12, 140), "e": (12,)}
for name, value in tensors.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e12
    print(name, "shape:", value.shape, "max magnitude:", float(np.max(np.abs(value))))

np.savez("/work/answer.npz", **tensors)
print("Minimum box lower bound of the 12 added preactivations:",
      float(np.min(lower + shift)))

# Store supplied inputs solely for a subsequent permitted EXECUTE check.
np.save("/work/verification_inputs.npy",
        np.array(W["calibration"][:8], dtype=np.float64, copy=True))
print("Wrote /work/answer.npz and 8 verification inputs.")
