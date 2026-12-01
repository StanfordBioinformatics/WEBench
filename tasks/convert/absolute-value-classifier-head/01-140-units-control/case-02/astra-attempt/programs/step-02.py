# WHY: Write the exact algebraic conversion using box bounds, and save eight
# unchanged calibration inputs for an EXECUTE-only numerical verification.
import numpy as np

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

B = (0.5 * A) @ S
a = (0.5 * A) @ b
lower = a + np.minimum(B * lo[None, :], B * hi[None, :]).sum(axis=1)
shift = np.maximum(0.0, 1.0 - lower)

V = np.vstack((S, B))
d = np.concatenate((b, a + shift))
C = np.hstack((0.5 * A, np.eye(12, dtype=np.float64)))
e = c - shift

for name, tensor, shape in [
    ("V", V, (140, 128)), ("d", d, (140,)),
    ("C", C, (12, 140)), ("e", e, (12,))
]:
    assert tensor.shape == shape
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()
    assert np.max(np.abs(tensor)) <= 1e12
    print(name, "max_abs =", float(np.max(np.abs(tensor))))

np.savez("/work/answer.npz", V=V, d=d, C=C, e=e)
np.save("/work/verify_inputs.npy",
        np.asarray(W["calibration"][:8], dtype=np.float64))

shifted_lower = d[128:] + np.minimum(
    V[128:] * lo[None, :], V[128:] * hi[None, :]
).sum(axis=1)
print("Minimum interval lower bound of affine units:", shifted_lower.min())
print("Affine bias identity roundoff:",
      np.max(np.abs((d[128:] + e) - (a + c))))
print("Saved /work/answer.npz")
