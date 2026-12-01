# WHY: Algebraically collapse the second-layer copies and expose the remaining diagonal gauge constraints.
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

d = np.load("/work/collapse1.npz")
F2 = d["F2"]
forms, mapping, scales = [], [], []
for i, v in enumerate(F2):
    p, s, err = primitive(v)
    key = tuple(p)
    if key not in forms:
        forms.append(key)
    mapping.append(forms.index(key))
    scales.append(s)
    print("second", i, "group", mapping[-1], "integer", p, "scale", s, "residual", err)
Q = np.array(forms, dtype=np.float64)
C3 = np.zeros((3, len(forms)))
for i, (g, s) in enumerate(zip(mapping, scales)):
    C3[:,g] += W["W3"][:,i] * s
C3 /= W["out_scale"][:,None]
c3 = W["b3"] / W["out_scale"]
print("Primitive first affine forms:\n", d["P"])
print("Primitive second affine forms:\n", Q)
print("Output weights in primitive gauges:\n", C3)
print("Output weights as rational numbers:")
for row in C3:
    print([str(Fraction(float(z)).limit_denominator(10000)) for z in row])
print("Output bias:", c3)
print("Maximum allowed integer first-layer scales:", np.floor(7/np.max(np.abs(d["P"]), axis=1)))
np.savez("/work/collapse2.npz", P=d["P"], Q=Q, mapping=mapping, scales=scales, C3=C3, c3=c3)
