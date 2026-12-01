# WHY: Layer-1 units all pair up via proportional signatures or are dead/always-active. Check whether the dead (kind 0) and always-active (kind 1) layer-1 units also pair up across networks; an unpaired one is likely the structural flaw causing D != 0.
import numpy as np
from math import gcd
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
A_W1=np.asarray(W['A_W1']); A_b1=np.asarray(W['A_b1'])
B_W1=np.asarray(W['B_W1']); B_b1=np.asarray(W['B_b1'])

def sig(vec):
    d = 1
    for f in vec: d = d*f.denominator//gcd(d, f.denominator)
    ints = [int(f*d) for f in vec]
    g = 0
    for v in ints: g = gcd(g, abs(v))
    if g == 0: return tuple([0]*len(vec))
    return tuple(v//g for v in ints)

def classify1(Wm, bm):
    s1=np.abs(Wm).sum(axis=1)
    ub=bm+s1; lb=bm-s1
    return (ub<=0), (lb>=0), (ub>0)&(lb<0)

dA,aA,mA = classify1(A_W1,A_b1)
dB,aB,mB = classify1(B_W1,B_b1)
print('A dead/active/amb:', dA.sum(), aA.sum(), mA.sum())
print('B dead/active/amb:', dB.sum(), aB.sum(), mB.sum())

# signatures of dead and active units
def sigs_of(mask, Wm, bm):
    out={}
    for i in np.flatnonzero(mask):
        vec=[F(float(Wm[i,j])) for j in range(16)]+[F(float(bm[i]))]
        out[i]=sig(vec)
    return out

sdA=sigs_of(dA,A_W1,A_b1); sdB=sigs_of(dB,B_W1,B_b1)
saA=sigs_of(aA,A_W1,A_b1); saB=sigs_of(aB,B_W1,B_b1)
print('\nDead units A:', sorted(sdA))
print('Dead units B:', sorted(sdB))
setSdB=set(sdB.values()); setSdA=set(sdA.values())
print('dead sigs A not in B:', {i:s for i,s in sdA.items() if s not in setSdB})
print('dead sigs B not in A:', {i:s for i,s in sdB.items() if s not in setSdA})
print('\nActive units A:', sorted(saA))
print('Active units B:', sorted(saB))
setSaB=set(saB.values()); setSaA=set(saA.values())
print('active sigs A not in B:', {i:s for i,s in saA.items() if s not in setSaB})
print('active sigs B not in A:', {i:s for i,s in saB.items() if s not in setSaA})
# also check: is any A dead/active unit's signature equal to an ambiguous unit's signature on the other side?
smA=sigs_of(mA,A_W1,A_b1); smB=sigs_of(mB,B_W1,B_b1)
setSmB=set(smB.values()); setSmA=set(smA.values())
print('\nA-dead sig present among B ambiguous:', [ (i,s) for i,s in sdA.items() if s in setSmB])
print('A-active sig present among B ambiguous:', [ (i,s) for i,s in saA.items() if s in setSmB])
print('B-dead sig present among A ambiguous:', [ (i,s) for i,s in sdB.items() if s in setSmA])
print('B-active sig present among A ambiguous:', [ (i,s) for i,s in saB.items() if s in setSmA])
# and cross: A active vs B dead etc.
print('A-active sig among B-dead:', [(i,s) for i,s in saA.items() if s in setSdB])
print('B-active sig among A-dead:', [(i,s) for i,s in saB.items() if s in setSdA])
