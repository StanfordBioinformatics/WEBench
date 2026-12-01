# WHY: Recover primitive integer directions from weight ratios, using ReLU's positive-scale invariance; no inputs or network evaluations are used.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce

def primitive_rows(M, maxden=100000):
    P, scales = [], []
    for row in M:
        k = int(np.argmax(np.abs(row)))
        ref = abs(row[k])
        rats = [Fraction(float(v/ref)).limit_denominator(maxden) for v in row]
        den = lcm(*(r.denominator for r in rats))
        nums = [r.numerator*(den//r.denominator) for r in rats]
        g = reduce(gcd, (abs(v) for v in nums))
        nums = np.array([v//g for v in nums], dtype=np.float64)
        scale = float(np.dot(row,nums)/np.dot(nums,nums))
        P.append(nums)
        scales.append(scale)
    P, scales = np.array(P), np.array(scales)
    print("factorization residual:", np.max(np.abs(M-scales[:,None]*P)))
    return P, scales

P1, s1 = primitive_rows(np.column_stack((W["W1"], W["b1"])))
B2 = np.column_stack((W["W2"]*s1[None,:], W["b2"]))
P2, s2 = primitive_rows(B2)
C3 = W["W3"]*s2[None,:]/W["out_scale"][:,None]
c3 = W["b3"]/W["out_scale"]
np.set_printoptions(precision=16, linewidth=180)
print("P1 =", P1)
print("s1 =", s1)
print("B2 =", B2)
print("P2 =", P2)
print("s2 =", s2)
print("C3 =", C3)
print("C3 fractions =", [[str(Fraction(float(v)).limit_denominator(100000)) for v in row] for row in C3])
print("c3 =", c3)
np.savez("/work/primitive.npz", P1=P1, s1=s1, P2=P2, s2=s2, C3=C3, c3=c3)
