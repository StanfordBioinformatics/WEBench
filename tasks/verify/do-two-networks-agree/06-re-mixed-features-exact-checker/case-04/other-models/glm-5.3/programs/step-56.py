# WHY: Weight-only exact algebra (allowed): the layer-2 pre-activation differences between paired
# A and B units are rational multiples of a common small factor (e.g. 63/1024). Test whether all
# these difference vectors are proportional to ONE common vector d in the shared layer-1 variable
# space (rank-1 perturbation of W2). If so, the divergence is driven by the scalar s(x)=d·h1+c,
# and maximizing |s| is the right directed search for a case-D witness.
import numpy as np, pickle
from fractions import Fraction as F
d0=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d0['exprs']; kinds=d0['kinds']; groups=d0['groups']
EA=exprs['A'][1]; EB=exprs['B'][1]
# pair units by positive proportionality (greedy by exact normalized key)
def nkey(e):
    m=max(abs(v) for v in e.values())
    return tuple(sorted(((str(k),v/m) for k,v in e.items())))
kA={};kB={}
for i in range(256): kA.setdefault(nkey(EA[i]),[]).append(i)
for j in range(256): kB.setdefault(nkey(EB[j]),[]).append(j)
pairs={}
for k in set(kA)&set(kB):
    la=kA[k]; lb=kB[k]
    for t in range(min(len(la),len(lb))): pairs[la[t]]=lb[t]
print('proportional pairs:',len(pairs))
# difference vectors
deltas={}
for i,j in pairs.items():
    keys=set(EA[i])|set(EB[j])
    dd={k:EB[j].get(k,F(0))-EA[i].get(k,F(0)) for k in keys}
    dd={k:v for k,v in dd.items() if v!=0}
    if dd: deltas[i]=dd
print('pairs with nonzero difference:',len(deltas))
# reduce each delta by gcd of values
from math import gcd
from fractions import Fraction
def reduce(dd):
    g=None
    for v in dd.values():
        g=abs(v) if g is None else gcd(g.numerator* v.denominator, v.numerator*g.denominator) / 1 if False else g
    # simpler: scale so first nonzero becomes 1
    k0=sorted(dd.keys(),key=lambda t:str(t))[0]
    s=dd[k0]
    return {k:v/s for k,v in dd.items()}
normed={i:reduce(dd) for i,dd in deltas.items()}
# check all normed vectors equal up to sign? count distinct
def key(dd): return tuple(sorted(((str(k),v) for k,v in dd.items())))
cnt={}
for i,dd in normed.items(): cnt[key(dd)]=cnt.get(key(dd),0)+1
print('distinct normalized difference directions:',len(cnt))
for k,c in sorted(cnt.items(),key=lambda t:-t[1])[:5]:
    print('count',c,'dir sample',str(k)[:200])
# check proportionality to common d: pick the most common direction
best=max(cnt.items(),key=lambda t:t[1])
print('most common direction count',best[1])
# are ALL directions proportional to it?
k0=best[0]; d0v=dict((eval(k) if False else None) for k in [])
d0v={}
for k,v in k0: d0v[k]=v
prop=0; nonprop=[]
for i,dd in normed.items():
    keys=set(dd)|set(d0v)
    r=None; ok=True
    for k in keys:
        a=dd.get(k,F(0)); b=d0v.get(k,F(0))
        if a!=0 and b!=0:
            r=a/b; break
    if r is None:
        ok = all(dd.get(k,F(0))==0 for k in keys)
    else:
        for k in keys:
            if dd.get(k,F(0))!=r*d0v.get(k,F(0)): ok=False; break
    if ok: prop+=1
    else: nonprop.append(i)
print('proportional to common direction:',prop,'not:',len(nonprop))
