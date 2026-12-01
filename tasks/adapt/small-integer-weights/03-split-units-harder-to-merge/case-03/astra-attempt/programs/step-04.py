# WHY: Complete the algebraic duplicate-unit reduction and recover output coefficients from weights alone.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

s = np.load("/work/source_weights.npz")
r = np.load("/work/reduced_stage1.npz")
P1, V2 = r["P1"], r["V2"]

def primitive(v):
    pivot = int(np.argmax(np.abs(v)))
    fs = [Fraction(float(t / abs(v[pivot]))).limit_denominator(20000) for t in v]
    den = lcm(*(f.denominator for f in fs))
    p = [f.numerator * (den // f.denominator) for f in fs]
    g = reduce(gcd, map(abs, p))
    p = np.array([t // g for t in p], dtype=np.float64)
    scale = np.dot(v, p) / np.dot(p, p)
    return p, scale

rows, groups, scales2 = [], [], []
for i, v in enumerate(V2):
    p, t = primitive(v)
    key = tuple(p)
    if key not in rows:
        rows.append(key)
        groups.append([])
    groups[rows.index(key)].append(i)
    scales2.append(t)
P2 = np.array(rows, dtype=np.float64)
scales2 = np.array(scales2)
B3 = np.column_stack([
    np.sum(s["W3"][:, g] * scales2[g], axis=1) for g in groups
])
C3 = B3 / s["out_scale"][:, None]
c3 = s["b3"] / s["out_scale"]
A3, a3 = np.rint(C3), np.rint(c3)
print("Second-layer groups:", groups)
print("Unrounded normalized output weights:\n", C3)
print("Maximum output coefficient rounding residual:", np.max(np.abs(C3-A3)))
print("Output bias rounding residual:", np.max(np.abs(c3-a3)))
assert np.max(np.abs(C3-A3)) < 1e-10
assert np.max(np.abs(c3-a3)) < 1e-10
answer = dict(A1=P1[:, :-1], a1=P1[:, -1],
              A2=P2[:, :-1], a2=P2[:, -1], A3=A3, a3=a3)
for name, arr in answer.items():
    assert np.all(arr == np.rint(arr)) and np.max(np.abs(arr)) <= 127
    print(name, "\n", arr.astype(int))
np.savez("/work/answer.npz", **answer)
mapping2 = np.empty(8, dtype=int)
for j, g in enumerate(groups):
    mapping2[g] = j
np.savez("/work/reduction_metadata.npz", scales2=scales2, mapping2=mapping2, B3=B3)
