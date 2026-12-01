# WHY: exact diagnostics: (1) do always-on L1 units' x-contributions to L2 cancel?
# (2) g-part pairing analysis at L2. Fractions throughout.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))

# L1 status (exact)
stat={}
for N in ["A","B"]:
    st=[]
    for i in range(256):
        lo=toF(Dnet[N]["b1"][i])-sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        hi=toF(Dnet[N]["b1"][i])+sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    stat[N]=st

onA=[i for i in range(256) if stat["A"][i]==1]
onB=[i for i in range(256) if stat["B"][i]==1]
# split constant (zero row) vs affine
constA=[i for i in onA if all(toF(Dnet["A"]["W1"][i,j])==0 for j in range(16))]
constB=[i for i in onB if all(toF(Dnet["B"]["W1"][i,j])==0 for j in range(16))]
affA=[i for i in onA if i not in constA]
affB=[i for i in onB if i not in constB]
print("A const units:",constA,[str(toF(Dnet["A"]["b1"][i])) for i in constA])
print("B const units:",constB,[str(toF(Dnet["B"]["b1"][i])) for i in constB])
print("A affine-on:",affA)
print("B affine-on:",affB)

# junk check: x-part matrix products
def xpart_matrix(N, on_units):
    W2=Dnet[N]["W2"]; W1=Dnet[N]["W1"]
    M=np.zeros((256,16),dtype=object); M[:,:]=F(0)
    for t in range(256):
        for j in on_units:
            w=toF(W2[t,j])
            if w==0: continue
            for c in range(16):
                M[t,c]+=w*toF(W1[j,c])
    return M
MA=xpart_matrix("A",onA); MB=xpart_matrix("B",onB)
nza=sum(1 for t in range(256) for c in range(16) if MA[t,c]!=0)
nzb=sum(1 for t in range(256) for c in range(16) if MB[t,c]!=0)
print("nonzero x-part entries A:",nza," B:",nzb)
# rank of the always-on row sets (are B's affine rows in the span of A's?)
def rref(rows):
    rows=[list(r) for r in rows]
    m=len(rows); n=len(rows[0]); rank=0
    for col in range(n):
        piv=None
        for r in range(rank,m):
            if rows[r][col]!=0: piv=r; break
        if piv is None: continue
        rows[rank],rows[piv]=rows[piv],rows[rank]
        pv=rows[rank][col]
        rows[rank]=[v/pv for v in rows[rank]]
        for r in range(m):
            if r!=rank and rows[r][col]!=0:
                f=rows[r][col]
                rows[r]=[rows[r][c]-f*rows[rank][c] for c in range(n)]
        rank+=1
        if rank==m: break
    return rows[:rank], rank
rowsA=[[toF(Dnet["A"]["W1"][i,j]) for j in range(16)]+[toF(Dnet["A"]["b1"][i])] for i in affA]
rowsB=[[toF(Dnet["B"]["W1"][i,j]) for j in range(16)]+[toF(Dnet["B"]["b1"][i])] for i in affB]
rA,rankA=rref(rowsA)
rB,rankB=rref(rowsB)
print("rank A affine-on rows:",rankA," rank B:",rankB)
# is each B row in span of A rows?
def in_span(basis, v):
    basis=[list(r) for r in basis]; v=list(v)
    for r in basis:
        # find pivot
        piv=next((i for i,x in enumerate(r) if x!=0),None)
        if piv is None: continue
        f=v[piv]/r[piv]
        v=[v[i]-f*r[i] for i in range(len(v))]
    return all(x==0 for x in v)
for idx,b in enumerate(rowsB):
    print(f"B affine-on unit {affB[idx]} in span of A's:", in_span(rA,b))
for idx,a in enumerate(rowsA):
    print(f"A affine-on unit {affA[idx]} in span of B's:", in_span(rB,a))
