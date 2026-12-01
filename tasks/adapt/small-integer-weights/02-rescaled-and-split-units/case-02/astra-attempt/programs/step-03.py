# WHY: Recover integer second-layer rays and collapse their outgoing weights by positive homogeneity.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import lcm, gcd
S = np.load('/work/source_weights.npz')
C = np.load('/work/collapsed1.npz')
np.set_printoptions(precision=14, suppress=True, linewidth=180)
V2 = C['V2']
groups, rays, scales, residuals = [], [], [], []
for i, v in enumerate(V2):
    pivot = np.argmax(np.abs(v))
    f = [Fraction(float(t)).limit_denominator(10000) for t in v / abs(v[pivot])]
    den = reduce(lcm, [t.denominator for t in f], 1)
    q = np.array([int(t*den) for t in f], dtype=np.int64)
    q //= reduce(gcd, [abs(int(t)) for t in q], 0)
    s = np.dot(v, q)/np.dot(q, q)
    e = np.max(np.abs(v - s*q))
    if not any(np.array_equal(q,r) for r in rays):
        rays.append(q)
        groups.append([])
    g = next(j for j,r in enumerate(rays) if np.array_equal(q,r))
    groups[g].append(i)
    scales.append(s)
    residuals.append(e)
R2 = np.array(rays, dtype=np.float64)
T2 = np.zeros((9, len(rays)))
for g, ids in enumerate(groups):
    T2[ids,g] = np.array(scales)[ids]
B3 = (S['W3'] @ T2) / S['out_scale'][:,None]
c3 = S['b3'] / S['out_scale']
print("Second-layer groups:", groups)
print("Second-layer primitive augmented rows:\n", R2)
print("Positive scales:", scales)
print("Maximum second-layer coefficient residual:", max(residuals))
print("Collapsed output weights:\n", B3)
print("Output weights, rational:", [[str(Fraction(float(t)).limit_denominator(10000)) for t in row] for row in B3])
print("Output biases:", c3)
np.savez('/work/collapsed2.npz', R1=C['R1'], T1=C['T1'], R2=R2, T2=T2, B3=B3, c3=c3)
