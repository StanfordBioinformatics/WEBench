# WHY: Weight-only analysis of my saved certificate attempt (cert2.pkl): layer-1 groups matched
# fully, but 102 layer-2 A groups had no B counterpart (and vice versa, equal counts). I inspect
# the pairwise differences between A-only and B-only layer-2 pre-activation expressions to find
# the structural relation (e.g., differing only in x-coefficients from kind-1 propagation, or in
# a few g-coefficients).
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; scales=d['scales']
NX=16
def code(l,k): return NX+l*512+k
# collect layer-2 (l index 1) expressions per group for A and B
def collect(net,l):
    out={}
    for i in range(256):
        if kinds[net][l][i]==2:
            g=groups[net][l][i]
            e=exprs[net][l][i]
            if g in out: continue
            out[g]=e
    return out
GA=collect('A',1); GB=collect('B',1)
onlyA=[g for g in GA if g in {x for x in GB}==False or not (g in GB)]
onlyA=sorted([g for g in GA if g not in GB])
onlyB=sorted([g for g in GB if g not in GA])
print('A-only',len(onlyA),'B-only',len(onlyB))
allvars=set()
for g in onlyA: allvars|=set(GA[g])
for g in onlyB: allvars|=set(GB[g])
print('num vars',len(allvars),'x-vars',sum(1 for v in allvars if v<NX))
# pairwise L1 distances
import itertools
def vec(e):
    return {k:v for k,v in e.items()}
best=[]
for g in onlyA:
    bestd=None;bg=None
    for h in onlyB:
        diff=0
        keys=set(GA[g])|set(GB[h])
        for k in keys:
            diff+=abs(GA[g].get(k,F(0))-GB[h].get(k,F(0)))
        if bestd is None or diff<bestd: bestd=diff; bg=h
    best.append((g,bg,bestd))
best.sort(key=lambda t:t[2])
print('closest pair distances (sorted):',[float(t[2]) for t in best[:20]])
print('largest:',[float(t[2]) for t in best[-5:]])
# print details for a few closest and a few far
for g,h,dist in best[:3]:
    print('--- A group',g,'B group',h,'dist',float(dist))
    print(' A:',{k:str(v) for k,v in sorted(GA[g].items(),key=lambda t:str(t[0]))})
    print(' B:',{k:str(v) for k,v in sorted(GB[h].items(),key=lambda t:str(t[0]))})
for g,h,dist in best[-2:]:
    print('--- A group',g,'B group',h,'dist',float(dist))
