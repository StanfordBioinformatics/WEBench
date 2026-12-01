# WHY: Investigate the structural relationship. The key insight: D vanishes at many random points but not near certain low-dim sets. Test whether y_A - y_B decomposes into a sum of terms each depending on few coordinates (e.g., only through layer-1 units). Compute the exact expressions: y_A and y_B as functions; check the linear span structure. Since both nets' layer-1 units are proportional pairs, the map x -> (h1_A, h1_B) is shared: for each A unit i there is a B unit j(i) with zB_j = c_ij * zA_i. Then B's layer-2 pre-activation = W2_B D_a S h1_A + b2_B where the shared map is (relu(zA)). Check whether W2_B columns are proportional to W2_A columns under the pairing (i.e., column j of B equals scalar * column i of A).
import numpy as np
from math import gcd
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
A_W1=np.asarray(W['A_W1']); A_b1=np.asarray(W['A_b1'])
B_W1=np.asarray(W['B_W1']); B_b1=np.asarray(W['B_b1'])
A_W2=np.asarray(W['A_W2']); B_W2=np.asarray(W['B_W2'])

def sig(vec):
    d=1
    for f in vec: d=d*f.denominator//gcd(d,f.denominator)
    ints=[int(f*d) for f in vec]
    g=0
    for v in ints: g=gcd(g,abs(v))
    if g==0: return tuple([0]*len(vec))
    return tuple(v//g for v in ints)

# build signature -> list of (net, idx) for all layer-1 units
sigmap={}
for i in range(256):
    vec=[F(float(A_W1[i,j])) for j in range(16)]+[F(float(A_b1[i]))]
    sigmap.setdefault(sig(vec),[]).append(('A',i))
for i in range(256):
    vec=[F(float(B_W1[i,j])) for j in range(16)]+[F(float(B_b1[i]))]
    sigmap.setdefault(sig(vec),[]).append(('B',i))

# for each group, check whether the W2 columns are proportional across A and B units in the group
import collections
report=[]
for s, members in sigmap.items():
    if s==tuple([0]*17): continue
    if len(s)==0: continue
    acols=[m for m in members if m[0]=='A']
    bcols=[m for m in members if m[0]=='B']
    if not acols or not bcols: continue
    # take first of each
    ia=acols[0][1]; ib=bcols[0][1]
    ca=A_W2[:,ia]; cb=B_W2[:,ib]
    # check proportional
    nz=np.union1d(np.flatnonzero(ca),np.flatnonzero(cb))
    if len(nz)==0: report.append((ia,ib,'both zero cols')); continue
    ratios=[]
    for k in nz:
        if ca[k]==0 or cb[k]==0:
            ratios.append(None); break
        ratios.append(F(float(ca[k]))/F(float(cb[k])))
        if ratios[-1]!=ratios[0]: ratios.append(None); break
    if ratios and ratios[-1] is not None and all(r==ratios[0] for r in ratios if r is not None):
        report.append((ia,ib,'proportional ratio',float(ratios[0])))
    else:
        report.append((ia,ib,'NOT proportional'))
nprop=sum(1 for r in report if r[2]=='NOT proportional')
print('groups checked:',len(report),'not proportional:',nprop)
from collections import Counter
print(Counter(r[2] for r in report))
for r in report[:30]: print(r)
