# WHY: Recover primitive integer first-layer directions and merge positively proportional units using weights only.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

S = np.load("/work/source_weights.npz")
F = np.column_stack([S["W1"], S["b1"]])
rows, scales, ids = [], [], []
for f in F:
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

P = np.array(rows, dtype=np.float64)
B2 = np.zeros((9, len(rows)))
for k, (idx, scale) in enumerate(zip(ids, scales)):
    B2[:, idx] += S["W2"][:, k] * scale
G = np.column_stack([B2, S["b2"]])
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print("Primitive first affine rows:\n", P)
print("Source first-layer group indices:", ids)
print("Positive scales:", scales)
print("Merged second-layer affine rows:\n", G)
for i, row in enumerate(G):
    nonzero = np.abs(row[np.abs(row) > 1e-10])
    print("row", i, "normalized by smallest nonzero:", row / min(nonzero))
np.savez("/work/reduced_first.npz", P=P, B2=B2, b2=S["b2"],
         first_scales=np.array(scales), first_ids=np.array(ids))
