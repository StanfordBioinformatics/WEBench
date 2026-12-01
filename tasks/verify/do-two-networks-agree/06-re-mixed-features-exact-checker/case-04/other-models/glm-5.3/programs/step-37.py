# WHY: Weight-only exact algebra (allowed): build the maximal exact-proportionality matching of
# layer-2 units between A and B (bipartite graph, scipy linear_sum_assignment on the exact
# ratio), then check the induced relation at layer 3 and the output. Also record the exact
# ratios (scales) for the matched pairs, since these reveal how B rescales A's units.
import numpy as np, pickle
from fractions import Fraction as F
from scipy.optimize import linear_sum_assignment
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']
EA=exprs['A'][1]; EB=exprs['B'][1]
kA=kinds['A'][1]; kB=kinds['B'][1]

# build exact proportional pairs (positive ratio), using normalized keys
def nkey(e):
    m=max(abs(v) for v in e.values())
    return tuple(sorted(((str(k),v/m) for k,v in e.items())))
kAmap={};kBmap={}
for i in range(256): kAmap.setdefault(nkey(EA[i]),[]).append(i)
for j in range(256): kBmap.setdefault(nkey(EB[j]),[]).append(j)
common=set(kAmap)&set(kBmap)
print('common normalized layer-2 classes:',len(common))
mA={};mB={}
npairs=0
for k in common:
    la=kAmap[k]; lb=kBmap[k]
    n=min(len(la),len(lb))
    for t in range(n):
        i=la[t]; j=lb[t]
        nA=max(abs(v) for v in EA[i].values()); nB=max(abs(v) for v in EB[j].values())
        r=nB/nA
        mA[i]=(j,r); mB[j]=(i,r); npairs+=1
print('matched pairs:',npairs)
unmA=[i for i in range(256) if i not in mA]
unmB=[j for j in range(256) if j not in mB]
print('unmatched A',len(unmA),'kinds',{k:sum(1 for i in unmA if kA[i]==k) for k in (0,1,2)})
print('unmatched B',len(unmB),'kinds',{k:sum(1 for j in unmB if kB[j]==k) for k in (0,1,2)})
# layer 3 check under this matching: expression of A unit i in terms of B's units
E3A=exprs['A'][2]; E3B=exprs['B'][2]
# map: B layer2 var -> A layer2 unit
# Compare A's layer-3 expression to B's layer-3 expression after substituting the matching.
# Expressions use g-codes; build translation between the two variable systems via unit pairs.
def translate(e):
    # e is in A's variable space: x and g[1, groupA(unit)]
    out={}
    for k,v in e.items():
        out[k]=out.get(k,F(0))+v
    return out
# Instead: check the OUTPUT difference directly at the end. First check layer-3 proportionality.
def nkey3(e):
    m=max(abs(v) for v in e.values())
    return tuple(sorted(((str(k),v/m) for k,v in e.items())))
# build matching for layer 3 as well
kAmap3={};kBmap3={}
for i in range(256): kAmap3.setdefault(nkey3(E3A[i]),[]).append(i)
for j in range(256): kBmap3.setdefault(nkey3(E3B[j]),[]).append(j)
common3=set(kAmap3)&set(kBmap3)
print('common normalized layer-3 classes:',len(common3))
mA3={};mB3={}
for k in common3:
    la=kAmap3[k]; lb=kBmap3[k]
    n=min(len(la),len(lb))
    for t in range(n):
        i=la[t]; j=lb[t]
        nA=max(abs(v) for v in E3A[i].values()); nB=max(abs(v) for v in E3B[j].values())
        mA3[i]=(j,nB/nA); mB3[j]=(i,nB/nA)
print('layer3 matched pairs:',len(mA3))
print('layer3 unmatched A',256-len(mA3),'B',256-len(mB3))
pickle.dump({'mA':{k:(v[0],str(v[1])) for k,v in mA.items()},
             'mB':{k:(v[0],str(v[1])) for k,v in mB.items()},
             'mA3':{k:(v[0],str(v[1])) for k,v in mA3.items()}},open('/work/match2.pkl','wb'))
