# WHY: The weights are preloaded in the global variable W (a dict). Retry the exact proportional-signature matching of layer-1 units between A and B.
import numpy as np
from math import gcd
from fractions import Fraction

W = globals().get('W') if isinstance(globals().get('W'), dict) else None
if W is None:
    W = {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}

def signature(row, bias):
    fr = [Fraction(float(v)) for v in list(row)+[float(bias)]]
    d = 1
    for f in fr: d = d*f.denominator//gcd(d, f.denominator)
    ints = [int(f*d) for f in fr]
    g = 0
    for v in ints: g = gcd(g, abs(v))
    if g==0: return (0,)*(len(ints))
    ints=[v//g for v in ints]
    for v in ints:
        if v!=0:
            if v<0: ints=[-u for u in ints]
            break
    return tuple(ints)

A1=np.asarray(W['A_W1']); B1=np.asarray(W['B_W1']); ab=np.asarray(W['A_b1']); bb=np.asarray(W['B_b1'])
sigA={}; sigB={}
for i in range(256):
    sigA.setdefault(signature(A1[i],ab[i]),[]).append(i)
    sigB.setdefault(signature(B1[i],bb[i]),[]).append(i)
print('distinct sigs A',len(sigA),'B',len(sigB))
common=set(sigA)&set(sigB)
print('common sigs',len(common))
matchedA=sum(len(sigA[s]) for s in common); matchedB=sum(len(sigB[s]) for s in common)
print('A units matched',matchedA,'B units matched',matchedB)
unmatchedA=[i for s,ii in sigA.items() if s not in common for i in ii]
unmatchedB=[i for s,ii in sigB.items() if s not in common for i in ii]
print('unmatched A count',len(unmatchedA),'first',unmatchedA[:20])
print('unmatched B count',len(unmatchedB),'first',unmatchedB[:20])
def bounds(Wm,b):
    ub=float(b)+sum(abs(float(w)) for w in Wm); lb=float(b)-sum(abs(float(w)) for w in Wm)
    return lb,ub
cntA={'zero':0,'one':0,'mixed':0}; mixedA=[]
for i in unmatchedA:
    lb,ub=bounds(A1[i],ab[i])
    t='zero' if ub<=0 else ('one' if lb>=0 else 'mixed')
    cntA[t]+=1
    if t=='mixed': mixedA.append((i,lb,ub))
print('unmatched A kinds:',cntA); print(mixedA[:10])
cntB={'zero':0,'one':0,'mixed':0}; mixedB=[]
for i in unmatchedB:
    lb,ub=bounds(B1[i],bb[i])
    t='zero' if ub<=0 else ('one' if lb>=0 else 'mixed')
    cntB[t]+=1
    if t=='mixed': mixedB.append((i,lb,ub))
print('unmatched B kinds:',cntB); print(mixedB[:10])
