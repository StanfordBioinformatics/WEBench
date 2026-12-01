# WHY: Recover integer directions and positive gauge scales using weight ratios only.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce
np.set_printoptions(precision=15, linewidth=180, suppress=True)

def primitive_row(v):
    ref = np.max(np.abs(v))
    fs = [Fraction(float(t/ref)).limit_denominator(10000) for t in v]
    den = lcm(*(f.denominator for f in fs))
    nums = [f.numerator*(den//f.denominator) for f in fs]
    g = reduce(gcd, nums)
    nums = [n//g for n in nums]
    n = np.array(nums, dtype=np.float64)
    scale = np.dot(v, n)/np.dot(n, n)
    return n, scale, np.max(np.abs(v-scale*n))

P1=[]; d1=[]; err1=[]
for row in np.column_stack([W["W1"], W["b1"]]):
    n,s,e=primitive_row(row)
    P1.append(n); d1.append(s); err1.append(e)
P1=np.array(P1); d1=np.array(d1)

M2 = np.column_stack([W["W2"]*d1[None,:], W["b2"]])
P2=[]; d2=[]; err2=[]
for row in M2:
    n,s,e=primitive_row(row)
    P2.append(n); d2.append(s); err2.append(e)
P2=np.array(P2); d2=np.array(d2)
P3 = W["W3"]*d2[None,:]/W["out_scale"][:,None]
p3 = W["b3"]/W["out_scale"]

print("P1 augmented:\n",P1)
print("d1:",d1, "row errors:",err1)
print("P2 augmented:\n",P2)
print("d2:",d2, "row errors:",err2)
print("P3:\n",P3)
print("p3:",p3)
print("P3 nearest-integer residual:", np.max(np.abs(P3-np.rint(P3))))
np.savez("/work/gauge.npz",P1=P1,d1=d1,P2=P2,d2=d2,P3=P3,p3=p3)
