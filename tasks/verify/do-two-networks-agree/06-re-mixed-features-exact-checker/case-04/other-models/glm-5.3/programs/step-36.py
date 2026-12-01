# WHY: Weight-only exact algebra (allowed): for the layer-2 units that my greedy pairing left
# unmatched, check the exact difference of pre-activation expressions between every A unit and
# every B unit (in the shared layer-1 variable space: x and g[1,·]). If a perfect matching with
# zero differences exists, the networks are equal and I can build a certificate; otherwise I
# count unmatched units (a mismatch count > 0 with full downstream influence suggests case D).
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']
EA=exprs['A'][1]; EB=exprs['B'][1]
kA=kinds['A'][1]; kB=kinds['B'][1]
# key of expression (all vars exact) -> list of unit indices per net
def key(e): return tuple(sorted(((str(k),v) for k,v in e.items())))
kAmap={}
for i in range(256):
    kAmap.setdefault(key(EA[i]),[]).append(i)
kBmap={}
for j in range(256):
    kBmap.setdefault(key(EB[j]),[]).append(j)
common=set(kAmap)&set(kBmap)
matchedA=set(); matchedB=set()
pairs={}
for k in common:
    la=kAmap[k]; lb=kBmap[k]
    for t in range(min(len(la),len(lb))):
        pairs[la[t]]=lb[t]; matchedA.add(la[t]); matchedB.add(lb[t])
print('exactly equal layer-2 units paired:',len(pairs))
unmA=[i for i in range(256) if i not in matchedA]
unmB=[j for j in range(256) if j not in matchedB]
print('unmatched A',len(unmA),'unmatched B',len(unmB))
print('kinds of unmatched A:',{k:sum(1 for i in unmA if kA[i]==k) for k in (0,1,2)})
print('kinds of unmatched B:',{k:sum(1 for j in unmB if kB[j]==k) for k in (0,1,2)})
# Are the unmatched units' expressions a permutation of one another up to exact equality?
print('unmatched A keys',len(set(key(EA[i]) for i in unmA)))
print('unmatched B keys',len(set(key(EB[j]) for j in unmB)))
# how many unmatched pairs are equal up to positive rescaling?
def prop(i,j):
    eA=EA[i]; eB=EB[j]
    ks=set(eA)|set(eB)
    nA=max((abs(v) for v in eA.values()),default=F(0))
    nB=max((abs(v) for v in eB.values()),default=F(0))
    if nA==0 or nB==0: return None
    cnt=0
    for k in ks:
        a=eA.get(k,F(0))/nA; b=eB.get(k,F(0))/nB
        if a!=b: return None
    return nB/nA
props={}
for i in unmA:
    for j in unmB:
        r=prop(i,j)
        if r is not None:
            props.setdefault((i,j),r)
print('positively proportional unmatched pairs:',len(props))
print('sample',list(props.items())[:5])
pickle.dump({'pairs':pairs,'unmA':unmA,'unmB':unmB,'props':{str(k):str(v) for k,v in props.items()}},open('/work/pairs3.pkl','wb'))
