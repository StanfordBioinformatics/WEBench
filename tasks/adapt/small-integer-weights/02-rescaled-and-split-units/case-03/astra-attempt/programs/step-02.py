# WHY: Recover primitive integer affine rows and algebraically merge proportional first-layer units.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
D = np.load("/work/source_weights.npz")
np.set_printoptions(precision=12, suppress=True, linewidth=180)
def primitive(v):
    nz = np.flatnonzero(np.abs(v) > 1e-12)
    ref = abs(v[nz[np.argmax(np.abs(v[nz]))]])
    fs = [Fraction(float(x / ref)).limit_denominator(10000) for x in v]
    den = lcm(*(f.denominator for f in fs))
    ints = np.array([int(f * den) for f in fs], dtype=np.int64)
    g = reduce(gcd, (abs(int(x)) for x in ints))
    ints //= g
    scale = float(np.dot(v, ints) / np.dot(ints, ints))
    err = np.max(np.abs(v - scale * ints))
    return ints, scale, err
M1 = np.column_stack([D["W1"], D["b1"]])
R1, s1, groups1 = [], [], []
for i, row in enumerate(M1):
    v, s, err = primitive(row)
    if not any(np.array_equal(v,r) for r in R1):
        R1.append(v)
    g = next(j for j,r in enumerate(R1) if np.array_equal(v,r))
    groups1.append(g)
    s1.append(s)
    print("layer1 row",i,"primitive",v,"scale",s,"residual",err,"group",g)
R1 = np.array(R1)
s1 = np.array(s1)
C2 = np.zeros((7, len(R1)))
for i,g in enumerate(groups1):
    C2[:,g] += D["W2"][:,i] * s1[i]
M2 = np.column_stack([C2,D["b2"]])
print("Reduced second affine matrix:\n",M2)
R2, s2, groups2 = [], [], []
for i,row in enumerate(M2):
    v,s,err = primitive(row)
    if not any(np.array_equal(v,r) for r in R2):
        R2.append(v)
    g = next(j for j,r in enumerate(R2) if np.array_equal(v,r))
    groups2.append(g)
    s2.append(s)
    print("layer2 row",i,"primitive",v,"scale",s,"residual",err,"group",g)
R2 = np.array(R2)
s2 = np.array(s2)
C3 = np.zeros((3,len(R2)))
for i,g in enumerate(groups2):
    C3[:,g] += D["W3"][:,i] * s2[i] / D["out_scale"]
c3 = D["b3"] / D["out_scale"]
print("Primitive A1 and a1:\n",R1)
print("Primitive A2 and a2:\n",R2)
print("Effective A3:\n",C3)
print("Effective a3:\n",c3)
np.savez("/work/reduced.npz", R1=R1,R2=R2,C3=C3,c3=c3,s1=s1,s2=s2,
         groups1=groups1,groups2=groups2,C2=C2)
