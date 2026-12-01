# WHY: Recover integer second-layer directions and merge duplicate units by positive homogeneity of ReLU.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

S = np.load("/work/source_weights.npz")
R = np.load("/work/reduced_first.npz")
G = np.column_stack([R["B2"], R["b2"]])
rows, scales, ids = [], [], []
for f in G:
    pivot = np.argmax(np.abs(f))
    ratios = [Fraction(float(v / abs(f[pivot]))).limit_denominator(10000) for v in f]
    den = lcm(*(r.denominator for r in ratios))
    ints = np.array([r.numerator * (den // r.denominator) for r in ratios], dtype=np.int64)
    ints //= reduce(gcd, map(abs, ints))
    scale = np.dot(f, ints) / np.dot(ints, ints)
    assert scale > 0
    assert np.max(np.abs(f - scale * ints)) < 1e-10
    matches = [i for i, row in enumerate(rows) if np.array_equal(row, ints)]
    if matches:
        idx = matches[0]
    else:
        idx = len(rows)
        rows.append(ints)
    ids.append(idx)
    scales.append(scale)

Q = np.array(rows, dtype=np.float64)
C3 = np.zeros((3, len(rows)))
for k, (idx, scale) in enumerate(zip(ids, scales)):
    C3[:, idx] += S["W3"][:, k] * scale
C3 /= S["out_scale"][:, None]
c3 = S["b3"] / S["out_scale"]
np.set_printoptions(precision=14, linewidth=160, suppress=True)
print("Primitive second affine rows:\n", Q)
print("Second-layer group indices:", ids)
print("Positive second-layer scales:", scales)
print("Recovered output matrix:\n", C3)
print("Recovered output bias:", c3)
print("Maximum output integrality residual:", max(np.max(abs(C3-np.rint(C3))), np.max(abs(c3-np.rint(c3)))))
np.savez("/work/reduced_second.npz", Q=Q, C3=C3, c3=c3,
         second_scales=np.array(scales), second_ids=np.array(ids))
