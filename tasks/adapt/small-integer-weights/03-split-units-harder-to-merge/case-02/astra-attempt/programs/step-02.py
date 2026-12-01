# WHY: Recover primitive integer first-layer directions and merge proportional units algebraically.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce

s = np.load("/work/source_weights.npz")
V = np.column_stack((s["W1"], s["b1"]))
def primitive(v):
    pivot = np.argmax(np.abs(v))
    fs = [Fraction(float(x / abs(v[pivot]))).limit_denominator(10000) for x in v]
    den = lcm(*(f.denominator for f in fs))
    q = np.array([int(f * den) for f in fs], dtype=np.int64)
    q //= reduce(gcd, (abs(int(x)) for x in q))
    scale = np.dot(v, q) / np.dot(q, q)
    return q, scale, np.max(np.abs(v - scale*q))

directions, scales, groups = [], [], []
for i,v in enumerate(V):
    q,t,err = primitive(v)
    matches = [j for j,p in enumerate(directions) if np.array_equal(q,p)]
    if matches:
        j = matches[0]
    else:
        j = len(directions)
        directions.append(q)
    scales.append(t); groups.append(j)
    print("source first unit", i, "group", j, "scale", t, "residual", err)

D1 = np.array(directions)
M = np.zeros((10,7))
M[np.arange(10), groups] = scales
B2 = s["W2"] @ M
V2 = np.column_stack((B2,s["b2"]))
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("Primitive augmented first layer:\n", D1)
print("Merged augmented second layer:\n", V2)
for i,v in enumerate(V2):
    q,t,err = primitive(v)
    print("source second unit", i, "integer direction",q, "scale",t,"residual",err)
np.savez("/work/merged.npz", D1=D1, M=M, B2=B2, V2=V2)
