# WHY: Recover primitive integer affine directions and merge positively proportional first-layer units using weights only.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
S = np.load("/work/source_weights.npz")
np.set_printoptions(precision=12, suppress=True, linewidth=180)

def integer_ray(v, maxden=10000):
    k = np.argmax(np.abs(v))
    fractions = [Fraction(float(t / v[k])).limit_denominator(maxden) for t in v]
    den = lcm(*(t.denominator for t in fractions))
    q = np.array([t.numerator * (den // t.denominator) for t in fractions], dtype=np.int64)
    g = reduce(gcd, (abs(int(t)) for t in q))
    q //= g
    if v[k] < 0: q = -q
    scale = np.dot(v, q) / np.dot(q, q)
    return q, scale, np.max(np.abs(v-scale*q))

V1 = np.column_stack([S["W1"], S["b1"]])
q1, s1, e1 = zip(*(integer_ray(v) for v in V1))
q1 = np.array(q1); s1 = np.array(s1)
print("Primitive first affine rows:\n", q1)
print("First positive scales:", s1)
print("First residuals:", e1)
unique, groups = [], []
for q in q1:
    key = tuple(q)
    if key not in unique: unique.append(key)
    groups.append(unique.index(key))
Q1 = np.array(unique)
B2 = np.zeros((10,len(unique)))
for i,g in enumerate(groups): B2[:,g] += S["W2"][:,i]*s1[i]
V2 = np.column_stack([B2, S["b2"]])
print("First groups:", groups)
print("Merged second affine rows:\n", V2)
print("Second normalized affine rows:")
for i,v in enumerate(V2):
    k = np.argmax(np.abs(v))
    print(i, v/v[k])
    q, s, e = integer_ray(v)
    print("  integer ray", q, "scale", s, "residual", e)
np.savez("/work/merged_first.npz", Q1=Q1, B2=B2, b2=S["b2"], s1=s1, groups1=np.array(groups))
