# WHY: Construct the stated exact rule detectors, source gates, and priority gates directly from weights.
import numpy as np

sw1 = np.asarray(W["source_W1"], dtype=np.float64)
sb1 = np.asarray(W["source_b1"], dtype=np.float64)
swo = np.asarray(W["source_Wo"], dtype=np.float64)
sbo = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
rule_out = np.asarray(W["rule_output"], dtype=np.float64)

d, h = sw1.shape
r = mask.shape[0]
n = h + r
upper = np.maximum(0.0, sb1 + np.maximum(sw1, 0.0).sum(axis=0))

W1 = np.zeros((d, n), dtype=np.float64)
W1[:, :h] = sw1
W1[:, h:] = (mask * (2.0 * value - 1.0)).T

b1 = np.zeros(n, dtype=np.float64)
b1[:h] = sb1
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -upper[None, :]
for i in range(r):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

b2 = np.zeros(n, dtype=np.float64)
Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = swo
Wo[h:, 0] = rule_out - sbo[0]
bo = sbo.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
expected = dict(W1=(8,13), b1=(13,), W2=(13,13),
                b2=(13,), Wo=(13,1), bo=(1,))
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64 and np.isfinite(a).all()

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Source-unit gating bounds:", upper)
print("Parameter count:", sum(a.size for a in tensors.values()))
