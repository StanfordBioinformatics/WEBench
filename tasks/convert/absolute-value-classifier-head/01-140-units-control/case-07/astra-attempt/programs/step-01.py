# WHY: Apply an exact weight-only conversion, using box bounds to keep the 12 affine-carrying absolute-value units positive.
import numpy as np

SW = np.asarray(W["src_W"], dtype=np.float64)
sb = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

B = 0.5 * (A @ SW)
a = c + 0.5 * (A @ sb)

# Exact interval extrema of each linear form over the supplied box.
lower = np.sum(np.where(B >= 0.0, B * lo, B * hi), axis=1)
upper = np.sum(np.where(B >= 0.0, B * hi, B * lo), axis=1)
offset = 1.0 - lower

V = np.vstack((SW, B))
d = np.concatenate((sb, offset))
C = np.concatenate((0.5 * A, np.eye(12, dtype=np.float64)), axis=1)
e = a - offset

tensors = {"V": V, "d": d, "C": C, "e": e}
expected = {"V": (140, 128), "d": (140,), "C": (12, 140), "e": (12,)}
for name, value in tensors.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e12
    print(name, value.shape, "max_abs =", float(np.max(np.abs(value))))

assert np.all(lower + offset > 0.0)
print("Extra-unit interval lower bounds:", lower + offset)
print("Extra-unit interval upper bounds:", upper + offset)

np.savez("/work/answer.npz", **tensors)
# Save supplied inputs for an EXECUTE-only numerical verification.
np.save("/work/verification_inputs.npy",
        np.asarray(W["calibration"][:8], dtype=np.float64))
print("Wrote /work/answer.npz and 8 verification inputs.")
