# WHY: targeted exact proportionality tests on the disputed always-on units, and
# structure of the unpaired always-on units (cancellation pairs?)
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
def row(N,i):
    return [toF(W[N+"_W1"][i,j]) for j in range(16)] + [toF(W[N+"_b1"][i])]
def prop(v,w):
    r=None
    for t in range(17):
        if v[t]!=0 and w[t]!=0:
            r=w[t]/v[t]; break
    if r is None: return None
    if all((w[t]==0)==(v[t]==0) for t in range(17)) and all(w[t]==r*v[t] for t in range(17)):
        return r
    return None
print("== disputed pairs ==")
for i in [73,75,92,203,221]:
    v=row("A",i)
    for j in [21,68,69,176,197]:
        r=prop(v,row("B",j))
        if r is not None: print("A",i,"~ B",j,"ratio",r)
print("== A unpaired on-units rows ==")
UA=[9,44,47,134,148,205,213]
for i in UA:
    v=row("A",i)
    print(i, [str(t) for t in v])
print("== B unpaired on-units rows ==")
UB=[17,85,136,202,215]
for j in UB:
    v=row("B",j)
    print(j, [str(t) for t in v])
print("== pairwise x-coeff cancellation ==")
import itertools
for N,U in [("A",UA),("B",UB)]:
    for a,b in itertools.combinations(U,2):
        va=row(N,a); vb=row(N,b)
        if all(va[t]+vb[t]==0 for t in range(16)):
            print(N,"pair",a,b,"sum const:",va[16]+vb[16])
