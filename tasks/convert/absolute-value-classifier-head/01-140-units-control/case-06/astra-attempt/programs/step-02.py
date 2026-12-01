# WHY: Construct the target by an exact algebraic identity and box bounds; copy eight calibration vectors solely for EXECUTE.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = 0.5 * (A @ S)
g = c + 0.5 * (A @ b)
lower = np.maximum(L, 0) @ lo + np.minimum(L, 0) @ hi
shift = np.maximum(0.0, -lower) + 1.0

V = np.concatenate((S, L), axis=0)
d = np.concatenate((b, shift))
C = np.concatenate((0.5 * A, np.eye(12, dtype=np.float64)), axis=1)
e = g - shift

tensors = dict(V=V, d=d, C=C, e=e)
expected = dict(V=(140, 128), d=(140,), C=(12, 140), e=(12,))
for name, x in tensors.items():
    assert x.shape == expected[name]
    assert x.dtype == np.float64
    assert np.isfinite(x).all()
    assert np.max(np.abs(x)) <= 1e12
    print(name, x.shape, "max magnitude", np.max(np.abs(x)))

np.savez("/work/answer.npz", **tensors)
np.save("/work/verification_inputs.npy",
        np.asarray(W["calibration"][:8], dtype=np.float64))
print("Residual-unit box lower bounds:", lower + shift)
print("Saved /work/answer.npz")
