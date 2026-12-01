# WHY: Merge proportional second-layer units and recover output weights by the exact positive-homogeneity mechanism.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
S = np.load("/work/source_weights.npz")
M = np.load("/work/merged_first.npz")
np.set_printoptions(precision=15, suppress=True, linewidth=180)

def integer_ray(v):
    k = np.argmax(np.abs(v))
    f = [Fraction(float(t/v[k])).limit_denominator(10000) for t in v]
    den = lcm(*(t.denominator for t in f))
    q = np.array([t.numerator*(den//t.denominator) for t in f],dtype=np.int64)
    q //= reduce(gcd,(abs(int(t)) for t in q))
    if v[k]<0: q=-q
    s = np.dot(v,q)/np.dot(q,q)
    return q,s,np.max(np.abs(v-s*q))

V2 = np.column_stack([M["B2"],M["b2"]])
q2,s2,e2 = zip(*(integer_ray(v) for v in V2))
q2=np.array(q2); s2=np.array(s2)
unique,groups=[],[]
for q in q2:
    key=tuple(q)
    if key not in unique: unique.append(key)
    groups.append(unique.index(key))
Q2=np.array(unique)
B3=np.zeros((3,len(unique)))
for i,g in enumerate(groups): B3[:,g] += S["W3"][:,i]*s2[i]
B3 /= S["out_scale"][:,None]
c3=S["b3"]/S["out_scale"]
print("Q1:\n", M["Q1"])
print("Q2:\n", Q2)
print("Second positive scales:",s2)
print("Second groups:",groups)
print("Second maximum residual:",max(e2))
print("Recovered output weights:\n",B3)
print("Recovered output biases:",c3)
print("Output weight distance to integer:\n", B3-np.rint(B3))
print("Output bias distance to integer:", c3-np.rint(c3))
np.savez("/work/recovered.npz", Q1=M["Q1"], Q2=Q2, B3=B3, c3=c3, s1=M["s1"], groups1=M["groups1"], s2=s2, groups2=np.array(groups))
