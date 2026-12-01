# WHY: Write the algebraic ReLU-to-absolute-value conversion using certified box shifts.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
SW = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

M = 0.5 * (A @ SW)
lower = np.maximum(M, 0) @ lo + np.minimum(M, 0) @ hi
s = 1.0 - lower

V = np.vstack((SW, M)).astype(np.float64)
d = np.concatenate((b, s)).astype(np.float64)
C = np.concatenate((0.5 * A, np.eye(12, dtype=np.float64)), axis=1)
e = c + 0.5 * (A @ b) - s

tensors = dict(V=V, d=d, C=C, e=e)
expected = dict(V=(140,128), d=(140,), C=(12,140), e=(12,))
for name, value in tensors.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e12
    print(name, value.shape, "max_abs", float(np.max(np.abs(value))))
np.savez("/work/answer.npz", **tensors)
print("Box lower bounds for added units:", lower + s)

# Save supplied inputs for an EXECUTE-only numerical verification.
indices = np.arange(0, 512, 64)
inputs = np.asarray(W["calibration"][indices], dtype=np.float64)
assert np.all(inputs >= lo) and np.all(inputs <= hi)
np.save("/work/verification_inputs.npy", inputs)
print("Verification calibration indices:", indices)
