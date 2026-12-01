# WHY: Recover primitive integer first-layer forms and algebraically merge positive-proportional units.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
np.set_printoptions(precision=12, suppress=True, linewidth=180)

def primitive(v):
    k = int(np.argmax(np.abs(v)))
    ratios = [Fraction(float(t / abs(v[k]))).limit_denominator(10000) for t in v]
    den = reduce(lcm, [r.denominator for r in ratios], 1)
    p = np.array([r.numerator * (den // r.denominator) for r in ratios], dtype=np.int64)
    g = reduce(gcd, [abs(int(z)) for z in p], 0)
    p //= g
    s = float(v @ p / (p @ p))
    return p, s, np.max(np.abs(v - s*p))

F = np.column_stack([W["W1"], W["b1"]])
forms, mapping, scales = [], [], []
for i, v in enumerate(F):
    p, s, err = primitive(v)
    key = tuple(p)
    if key not in forms:
        forms.append(key)
    mapping.append(forms.index(key))
    scales.append(s)
    print("first", i, "group", mapping[-1], "integer", p, "scale", s, "residual", err)
P = np.array(forms, dtype=np.float64)
C2 = np.zeros((8, len(forms)))
for i, (g, s) in enumerate(zip(mapping, scales)):
    C2[:, g] += W["W2"][:, i] * s
F2 = np.column_stack([C2, W["b2"]])
print("Merged second-layer affine weights:\n", F2)
print("Second-layer rows normalized by largest magnitude:\n", F2 / np.max(np.abs(F2), axis=1)[:,None])
np.savez("/work/collapse1.npz", P=P, mapping=mapping, scales=scales, C2=C2, F2=F2)
