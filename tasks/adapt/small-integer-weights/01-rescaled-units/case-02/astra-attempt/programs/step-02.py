# WHY: Recover integer weights using positive ReLU gauge transformations,
# based only on the supplied weight tensors.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

def primitive_row(v):
    v = np.asarray(v, dtype=np.float64)
    pivot = float(np.max(np.abs(v)))
    if pivot == 0:
        return np.zeros_like(v), 1.0
    ratios = [Fraction(float(z / pivot)).limit_denominator(10000) for z in v]
    denominator = reduce(lcm, (r.denominator for r in ratios), 1)
    ints = [r.numerator * (denominator // r.denominator) for r in ratios]
    common = reduce(gcd, (abs(z) for z in ints), 0)
    p = np.array([z // common for z in ints], dtype=np.float64)
    scale = float(np.dot(v, p) / np.dot(p, p))
    assert scale > 0
    assert np.max(np.abs(v - scale*p)) < 1e-10
    return p, scale

B1 = np.column_stack([W["W1"], W["b1"]])
rows1 = [primitive_row(row) for row in B1]
P1 = np.stack([r[0] for r in rows1])
s1 = np.array([r[1] for r in rows1])
A1, a1 = P1[:, :6], P1[:, 6]

B2 = np.column_stack([W["W2"] * s1[None, :], W["b2"]])
rows2 = [primitive_row(row) for row in B2]
P2 = np.stack([r[0] for r in rows2])
s2 = np.array([r[1] for r in rows2])
A2, a2 = P2[:, :7], P2[:, 7]

raw_A3 = W["W3"] * s2[None, :] / W["out_scale"][:, None]
raw_a3 = W["b3"] / W["out_scale"]
A3, a3 = np.rint(raw_A3), np.rint(raw_a3)
assert np.max(np.abs(raw_A3 - A3)) < 1e-10
assert np.max(np.abs(raw_a3 - a3)) < 1e-10

answer = dict(A1=A1, a1=a1, A2=A2, a2=a2, A3=A3, a3=a3)
for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert np.all(arr == np.rint(arr))
    assert np.max(np.abs(arr)) <= float(W["weight_bound"][0])
    print(name, arr)
np.savez("/work/answer.npz", **answer)
np.savez("/work/gauge.npz", s1=s1, s2=s2)

print("Positive hidden scales:", s1, s2)
print("First-layer factorization residual:", np.max(np.abs(B1-s1[:, None]*P1)))
print("Second-layer factorization residual:", np.max(np.abs(B2-s2[:, None]*P2)))
print("Output normalized residual:", np.max(np.abs(raw_A3-A3)))
print("Output bias normalized residual:", np.max(np.abs(raw_a3-a3)))
