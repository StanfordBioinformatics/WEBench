# WHY: Construct the exact ReLU-to-absolute-value conversion from weights and
# domain bounds, and save eight unchanged calibration inputs for EXECUTE.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = (0.5 * A) @ S
lower = np.maximum(L, 0) @ lo + np.minimum(L, 0) @ hi
r = np.maximum(0.0, -lower) + 1.0

V = np.vstack((S, L))
d = np.concatenate((b, r))
C = np.hstack((0.5 * A, np.eye(12, dtype=np.float64)))
e = c + (0.5 * A) @ b - r

answer = dict(V=V, d=d, C=C, e=e)
expected = dict(V=(140, 128), d=(140,), C=(12, 140), e=(12,))
for key, value in answer.items():
    assert value.shape == expected[key]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e12
assert np.all(lower + r >= 1.0 - 1e-12)

np.savez("/work/answer.npz", **answer)
inputs = np.array(W["calibration"][:8], dtype=np.float64, copy=True)
assert np.all((inputs >= lo) & (inputs <= hi))
np.save("/work/verification_inputs.npy", inputs)

print("Saved /work/answer.npz")
print("Minimum certified added-unit preactivation:", float(np.min(lower + r)))
print("Maximum absolute submitted coefficient:",
      max(float(np.max(np.abs(value))) for value in answer.values()))
