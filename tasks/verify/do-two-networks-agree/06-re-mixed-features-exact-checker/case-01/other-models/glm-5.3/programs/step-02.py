# WHY: Test whether layer-1 units of A and B are proportional (same function up to a positive scale), which is the basis of a kind-2 group certificate. Use exact dyadic-rational normalization (multiply by power of two, divide by integer gcd) to get canonical signatures and match units across networks.
import numpy as np
from math import gcd
from fractions import Fraction

W = {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}

def to_frac(x): return Fraction(x).limit_denominator(10**9) if not float(x).is_integer() else Fraction(int(x))

def dyadic_scale(x):
    # smallest 2^k such that x*2^k is integer
    f = Fraction(x)
    return f.denominator  # denominator is a power of two for dyadic

def signature(row, bias):
    # canonical form of (row, bias) under positive scaling, as exact integers tuple
    fr = [Fraction(v) for v in list(row)+[bias]]
    # multiply by lcm of denominators
    d = 1
    for f in fr: d = d*f.denominator//gcd(d, f.denominator)
    ints = [int(f*d) for f in fr]
    g = 0
    for v in ints: g = gcd(g, abs(v))
    if g==0: return (0,)*(len(ints))
    ints=[v//g for v in ints]
    # ensure first nonzero positive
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
# check whether unmatched units are degenerate (kind 0: upper bound <=0, or kind1: lower bound>=0)
def bounds(Wm,b):
    # over [-1,1]^16
    ub=b+sum(abs(w) for w in Wm); lb=b-sum(abs(w) for w in Wm)
    return lb,ub
kindsA=[]
for i in unmatchedA:
    lb,ub=bounds(A1[i],ab[i])
    kindsA.append((i,lb,ub,'zero' if ub<=0 else ('one' if lb>=0 else 'mixed')))
print('unmatched A kinds:', [k[3] for k in kindsA].count('zero'),'zero',[k[3] for k in kindsA].count('one'),'one',[k[3] for k in kindsA].count('mixed'),'mixed')
print([k for k in kindsA if k[3]=='mixed'][:10])
kindsB=[]
for i in unmatchedB:
    lb,ub=bounds(B1[i],bb[i])
    kindsB.append((i,lb,ub,'zero' if ub<=0 else ('one' if lb>=0 else 'mixed')))
print('unmatched B kinds:', [k[3] for k in kindsB].count('zero'),'zero',[k[3] for k in kindsB].count('one'),'one',[k[3] for k in kindsB].count('mixed'),'mixed')
print([k for k in kindsB if k[3]=='mixed'][:10])
