# WHY: test whether B is a rescaled copy of A: for each paired L1 unit (A unit j, B unit j' with
# B row = r*A row), check whether W2B[:,j'] * r == W2A[:,j]. Pure weight algebra.
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
# build exact pairing of L1 rows (all units) by proportionality with ratio
rowsA=[[toF(W["A_W1"][i,j]) for j in range(16)]+[toF(W["A_b1"][i])] for i in range(256)]
rowsB=[[toF(W["B_W1"][i,j]) for j in range(16)]+[toF(W["B_b1"][i])] for i in range(256)]
def prop(v,w):
    r=None
    for t in range(17):
        if v[t]!=0 and w[t]!=0:
            r=w[t]/v[t]; break
    if r is None: return None
    if all((w[t]==0)==(v[t]==0) for t in range(17)) and all(w[t]==r*v[t] for t in range(17)):
        return r
    return None
pairs=[]  # (jA, jB, r)
usedB=set()
for i in range(256):
    for j in range(256):
        if j in usedB: continue
        r=prop(rowsA[i],rowsB[j])
        if r is not None:
            pairs.append((i,j,r)); usedB.add(j); break
print("paired L1 units:",len(pairs),"of 256; B used:",len(usedB))
# column compensation check
ok=0; bad=[]
W2A=W["A_W2"]; W2B=W["B_W2"]
for iA,iB,r in pairs:
    colA=[toF(W2A[t,iA]) for t in range(256)]
    colB=[toF(W2B[t,iB]) for t in range(256)]
    if all(colB[t]*r==colA[t] for t in range(256)): ok+=1
    else: bad.append((iA,iB,r))
print("columns compensating exactly:",ok,"bad:",len(bad))
print("bad pairs (first 10):",bad[:10])
