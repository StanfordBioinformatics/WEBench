# WHY: Merge second-layer duplicates and express the output map in the target output units.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce

s = np.load("/work/source_weights.npz")
m = np.load("/work/merged.npz")
V2 = m["V2"]
directions, scales, groups = [], [], []
for i,v in enumerate(V2):
    pivot = np.argmax(np.abs(v))
    fs = [Fraction(float(x/abs(v[pivot]))).limit_denominator(10000) for x in v]
    den = lcm(*(f.denominator for f in fs))
    q = np.array([int(f*den) for f in fs],dtype=np.int64)
    q //= reduce(gcd, (abs(int(x)) for x in q))
    t = np.dot(v,q)/np.dot(q,q)
    match = [j for j,p in enumerate(directions) if np.array_equal(q,p)]
    if match:
        j = match[0]
    else:
        j = len(directions); directions.append(q)
    scales.append(t); groups.append(j)
D2 = np.array(directions)
M2 = np.zeros((8,5))
M2[np.arange(8),groups] = scales
B3 = (s["W3"] @ M2) / s["out_scale"][:,None]
c3 = s["b3"]/s["out_scale"]
np.set_printoptions(precision=15,suppress=True,linewidth=180)
print("Primitive augmented second layer:\n", D2)
print("Normalized output weights:\n", B3)
print("Rational output weights:")
for row in B3:
    print([str(Fraction(float(x)).limit_denominator(10000)) for x in row])
print("Normalized output bias:",c3)
print("Output rational reconstruction residual:",max(
    abs(float(x)-float(Fraction(float(x)).limit_denominator(10000))) for x in B3.flat))
np.savez("/work/primitive.npz", D1=m["D1"], D2=D2, B3=B3, c3=c3, M=m["M"], M2=M2)
