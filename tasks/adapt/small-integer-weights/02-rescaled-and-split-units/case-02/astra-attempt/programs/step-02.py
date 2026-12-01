# WHY: Recover integer first-layer rays and algebraically merge positively proportional units.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import lcm, gcd
S = np.load('/work/source_weights.npz')
np.set_printoptions(precision=12, suppress=True, linewidth=180)
V1 = np.column_stack([S['W1'], S['b1']])
def primitive_ray(v):
    pivot = np.argmax(np.abs(v))
    ratios = v / abs(v[pivot])
    f = [Fraction(float(t)).limit_denominator(10000) for t in ratios]
    den = reduce(lcm, [t.denominator for t in f], 1)
    q = np.array([int(t * den) for t in f], dtype=np.int64)
    d = reduce(gcd, [abs(int(t)) for t in q], 0)
    q //= d
    s = np.dot(v, q) / np.dot(q, q)
    err = np.max(np.abs(v - s*q))
    return q, s, err
groups, rays, scales, residuals = [], [], [], []
for i, v in enumerate(V1):
    q,s,e = primitive_ray(v)
    if not any(np.array_equal(q,r) for r in rays):
        rays.append(q)
        groups.append([])
    g = next(j for j,r in enumerate(rays) if np.array_equal(q,r))
    groups[g].append(i)
    scales.append(s)
    residuals.append(e)
R1 = np.array(rays, dtype=np.float64)
T1 = np.zeros((12, len(rays)))
for g, ids in enumerate(groups):
    T1[ids, g] = np.array(scales)[ids]
B2 = S['W2'] @ T1
V2 = np.column_stack([B2, S['b2']])
print("First-layer groups:", groups)
print("First-layer primitive augmented rows:\n", R1)
print("Positive scales:", scales)
print("Maximum first-layer coefficient residual:", max(residuals))
print("Collapsed second-layer augmented matrix:\n", V2)
for i,v in enumerate(V2):
    pivot = np.argmax(np.abs(v))
    print("row", i, "normalized:", v/abs(v[pivot]))
    print("rational ratios:", [str(Fraction(float(t)).limit_denominator(10000)) for t in v/abs(v[pivot])])
np.savez('/work/collapsed1.npz', R1=R1, T1=T1, V2=V2)
