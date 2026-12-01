# WHY: Weight-only exact algebra (allowed): layer-1 is fully shared in cert2 (190/190 groups).
# The 102 unshared layer-2 groups on each side must then be examined: pair A and B layer-2
# units and compute the exact difference of their pre-activation expressions in the shared
# variable space (x and g[1,·]). If the differences are exactly zero for a proper pairing,
# case E with a fixable certificate; if genuinely nonzero, case D is likely.
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; scales=d['scales']; guint=d['guint']
NX=16
def code(l,k): return NX+l*512+k
# layer-2 expressions per unit (index l=1)
EA=exprs['A'][1]; EB=exprs['B'][1]
kA=kinds['A'][1]; kB=kinds['B'][1]
gA=groups['A'][1]; gB=groups['B'][1]
# pair units: first by shared groups, then by minimal normalized distance
pairs={}
for i in range(256):
    if kA[i]==2:
        for j in range(256):
            if kB[j]==2 and gB[j]==gA[i]:
                pairs[i]=j; break
usedB=set(pairs.values())
unmA=[i for i in range(256) if kA[i]==2 and i not in pairs]
unmB=[j for j in range(256) if kB[j]==2 and j not in usedB]
print('paired via shared groups:',len(pairs),'unmatched A',len(unmA),'unmatched B',len(unmB))
def norm(e):
    m=max(abs(v) for v in e.values())
    return {k:v/m for k,v in e.items()}
nA={i:norm(EA[i]) for i in unmA}; nB={j:norm(EB[j]) for j in unmB}
D=np.zeros((len(unmA),len(unmB)))
for a,i in enumerate(unmA):
    for b,j in enumerate(unmB):
        keys=set(nA[i])|set(nB[j])
        D[a,b]=float(sum(abs(nA[i].get(k,F(0))-nB[j].get(k,F(0))) for k in keys))
# greedy 1-1 matching by ascending distance
order=np.dstack(np.unravel_index(np.argsort(D,axis=None),D.shape))[0]
usedA=set()
for a,b in order:
    i=unmA[a]; j=unmB[b]
    if i in pairs or j in usedB: continue
    pairs[i]=j; usedB.add(j)
print('total pairs',len(pairs))
# exact differences
def diffexpr(i,j):
    eA=EA[i]; eB=EB[j]
    keys=set(eA)|set(eB)
    return {k:eA.get(k,F(0))-eB.get(k,F(0)) for k in keys if eA.get(k,F(0))-eB.get(k,F(0))!=0}
zero=0; nz=[]
for i,j in pairs.items():
    dd=diffexpr(i,j)
    if not dd: zero+=1
    else: nz.append((i,j,dd))
print('pairs with EXACTLY EQUAL expressions:',zero,'nonzero:',len(nz))
# analyze nonzero differences
from collections import Counter
varcount=Counter(); magn=[]
for i,j,dd in nz:
    for k,v in dd.items(): varcount[k]+=1; magn.append(abs(v))
magn=np.array([float(m) for m in magn])
print('num nonzero coefficients total',len(magn),'median |coef|',np.median(magn),'max',magn.max())
print('most common difference variables:',varcount.most_common(15))
# also handle kind-1 layer-2 units: pair them too? count
print('A layer2 kind1:',kA.count(1),'B layer2 kind1:',kB.count(1))
print('A layer2 kind0:',kA.count(0),'B:',kB.count(0))
# show a few difference expressions
for i,j,dd in nz[:3]:
    print('pair',i,j,{k:str(v) for k,v in sorted(dd.items(),key=lambda t:str(t[0]))})
pickle.dump({'pairs':pairs,'nz':[(i,j,{k:str(v) for k,v in dd.items()}) for i,j,dd in nz]},open('/work/pairs2.pkl','wb'))
