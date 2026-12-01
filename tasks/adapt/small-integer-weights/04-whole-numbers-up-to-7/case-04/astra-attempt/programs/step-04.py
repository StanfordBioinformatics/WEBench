# WHY: Solve integer gauge constraints from weight tensors alone, then write an algebraically equivalent candidate.
import numpy as np
from fractions import Fraction
from itertools import product
from math import gcd, lcm
from functools import reduce

D = np.load("/work/source_weights.npz")
R = np.load("/work/reduction.npz")
U1 = R["U1"]
U2, g2 = [], []
for p in R["p2"]:
    matches = [i for i,u in enumerate(U2) if np.array_equal(p,u)]
    if matches:
        g2.append(matches[0])
    else:
        g2.append(len(U2)); U2.append(p)
U2 = np.array(U2)
g2 = np.array(g2)
T20 = np.zeros((9,6))
T20[np.arange(9),g2] = R["s2"]
C3 = (D["W3"] @ T20) / D["out_scale"][:,None]
c3 = D["b3"] / D["out_scale"]
np.set_printoptions(precision=12, suppress=True, linewidth=160)
print("Second grouping:", g2)
print("Canonical output weights:\n", C3)
print("Normalized output bias:", c3)
assert np.max(np.abs(c3-np.rint(c3))) < 1e-9
assert np.max(np.abs(np.rint(c3))) <= 7

solutions = []
ranges = [range(1, 7//int(np.max(np.abs(row)))+1) for row in U1]
for multipliers in product(*ranges):
    m1 = np.array(multipliers)
    Q2, t2 = [], []
    for row in U2:
        fr = [Fraction(int(row[j]),int(m1[j])) for j in range(6)] + [Fraction(int(row[6]))]
        den = lcm(*(v.denominator for v in fr))
        ints = [int(v*den) for v in fr]
        g = reduce(gcd, (abs(v) for v in ints))
        Q2.append(np.array(ints,dtype=np.int64)//g)
        t2.append(Fraction(g,den))
    Q2 = np.array(Q2)
    m2, output_columns = [], []
    for j,row in enumerate(Q2):
        options = []
        for k in range(1, 7//int(np.max(np.abs(row)))+1):
            col = C3[:,j]*float(t2[j])/k
            z = np.rint(col)
            if np.max(np.abs(col-z)) < 1e-8 and np.max(np.abs(z)) <= 7:
                options.append((k,z))
        if not options:
            break
        k,z = options[0]
        m2.append(k); output_columns.append(z)
    if len(m2) != 6:
        continue
    m2 = np.array(m2)
    candidate = {
        "A1": (U1[:,:6]*m1[:,None]).astype(np.float64),
        "a1": (U1[:,6]*m1).astype(np.float64),
        "A2": (Q2[:,:6]*m2[:,None]).astype(np.float64),
        "a2": (Q2[:,6]*m2).astype(np.float64),
        "A3": np.column_stack(output_columns).astype(np.float64),
        "a3": np.rint(c3).astype(np.float64)
    }
    solutions.append((candidate,m1,m2,np.array([float(v) for v in t2])))

print("Feasible first-layer gauge choices:", len(solutions))
assert solutions
candidate,m1,m2,t2 = solutions[0]
np.savez("/work/answer.npz", **candidate)
T1 = R["T1"]/m1[None,:]
T2 = T20*(t2/m2)[None,:]
np.savez("/work/gauge_certificate.npz", T1=T1,T2=T2,m1=m1,m2=m2,t2=t2,g2=g2)
print("Chosen first multipliers:", m1)
print("Chosen second multipliers:", m2, "primitive scale factors:", t2)
for k,v in candidate.items():
    print(k, "\n", v)
print("Saved /work/answer.npz")
