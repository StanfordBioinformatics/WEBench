# WHY: Construct the target analytically using Boolean match detectors,
# global source-unit bounds, and first-match priority gates; no fitting or execution.
import numpy as np
from pathlib import Path

A = np.array(W["source_W1"], dtype=np.float64, copy=True)
b = np.array(W["source_b1"], dtype=np.float64, copy=True)
c = np.array(W["source_Wo"], dtype=np.float64, copy=True)
d = np.array(W["source_bo"], dtype=np.float64, copy=True)
mask = np.array(W["rule_mask"], dtype=np.float64, copy=True)
value = np.array(W["rule_value"], dtype=np.float64, copy=True)
rule_out = np.array(W["rule_output"], dtype=np.float64, copy=True)

assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

n, h = A.shape
R = mask.shape[0]
width = h + R
upper = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
gate = upper + 1.0

W1 = np.zeros((n, width), dtype=np.float64)
W1[:, :h] = A
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1 = np.concatenate((b, 1.0 - (mask * value).sum(axis=1)))

W2 = np.zeros((width, width), dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -gate[None, :]
for i in range(R):
    W2[h+i, h+i] = 1.0
    W2[h:h+i, h+i] = -1.0
b2 = np.zeros(width, dtype=np.float64)

Wo = np.zeros((width, 1), dtype=np.float64)
Wo[:h, :] = c
Wo[h:, 0] = rule_out - d[0]
bo = d.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
expected = dict(W1=(8,13), b1=(13,), W2=(13,13),
                b2=(13,), Wo=(13,1), bo=(1,))
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.all(a * 4.0 == np.round(a * 4.0))

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Source suppression coefficients:", gate)
print("All target coefficients are exactly representable quarter-integers.")
