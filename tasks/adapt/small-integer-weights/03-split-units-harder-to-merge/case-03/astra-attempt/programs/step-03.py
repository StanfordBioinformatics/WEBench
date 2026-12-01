# WHY: Recover primitive integer row directions and merge positively proportional units using weights only.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
s = np.load("/work/source_weights.npz")

def primitive(v, maxden=20000):
    pivot = int(np.argmax(np.abs(v)))
    f = [Fraction(float(t / abs(v[pivot]))).limit_denominator(maxden) for t in v]
    den = lcm(*(z.denominator for z in f))
    ints = [z.numerator * (den // z.denominator) for z in f]
    g = reduce(gcd, map(abs, ints))
    ints = np.array([z // g for z in ints], dtype=np.float64)
    scale = np.dot(v, ints) / np.dot(ints, ints)
    err = np.max(np.abs(v - scale * ints))
    return ints, scale, err

V1 = np.column_stack([s["W1"], s["b1"]])
rows, groups, scales = [], [], []
for i, v in enumerate(V1):
    p, t, e = primitive(v, 127)
    key = tuple(p)
    if key not in rows:
        rows.append(key)
        groups.append([])
    groups[rows.index(key)].append(i)
    scales.append(t)
    print("Layer 1", i, "primitive", p.astype(int), "scale", t, "error", e)
P1 = np.array(rows)
scales = np.array(scales)
B2 = np.column_stack([
    np.sum(s["W2"][:, g] * scales[g], axis=1) for g in groups
])
V2 = np.column_stack([B2, s["b2"]])
print("First-layer groups:", groups)
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("Merged second-layer affine rows:\n", V2)
for i, v in enumerate(V2):
    p, t, e = primitive(v)
    print("Layer 2", i, "primitive", p, "scale", t, "error", e)
np.savez("/work/reduced_stage1.npz", P1=P1, scales1=scales, V2=V2)
