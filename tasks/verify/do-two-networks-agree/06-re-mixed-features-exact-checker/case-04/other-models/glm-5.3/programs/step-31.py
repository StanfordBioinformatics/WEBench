# WHY: Weight-only analysis (allowed): compare layer-3 A-only vs B-only pre-activation
# expressions pairwise to see whether B's layer-3 expressions are the same linear forms as A's
# but paired differently (e.g. permutations among groups), which would explain why my grouping
# produced no shared groups. Also count how many distinct normalized expressions each side has.
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; scales=d['scales']; guint=d['guint']
NX=16
def collect(net,l):
    out={}
    for i in range(256):
        if kinds[net][l][i]==2:
            g=groups[net][l][i]
            if g not in out: out[g]=exprs[net][l][i]
    return out
GA=collect('A',2); GB=collect('B',2)
print('layer3 groups: A',len(GA),'B',len(GB))
# normalize by max abs value and compare multisets
def normkey(e):
    m=max(abs(v) for v in e.values())
    return tuple(sorted(((str(k),v/m) for k,v in e.items())))
kA={};kB={}
for g,e in GA.items(): kA.setdefault(normkey(e),[]).append(g)
for g,e in GB.items(): kB.setdefault(normkey(e),[]).append(g)
common=set(kA)&set(kB)
print('identical normalized layer-3 expression classes shared:',len(common))
print('A classes',len(kA),'B classes',len(kB))
# distance matrix on A-only vs B-only using max-abs normalization
def norm(e):
    m=max(abs(v) for v in e.values())
    return {k:v/m for k,v in e.items()}
onlyA=sorted(set(GA)-set(GB)); onlyB=sorted(set(GB)-set(GA))
print('A-only',len(onlyA),'B-only',len(onlyB))
nA={g:norm(GA[g]) for g in onlyA}; nB={h:norm(GB[h]) for h in onlyB}
D=np.zeros((len(onlyA),len(onlyB)))
for a,g in enumerate(onlyA):
    for b,h in enumerate(onlyB):
        keys=set(nA[g])|set(nB[h])
        D[a,b]=float(sum(abs(nA[g].get(k,F(0))-nB[h].get(k,F(0))) for k in keys))
rowmin=np.sort(D.min(axis=1))
print('layer3 row-min distances:',np.round(rowmin[:20],4),'...max',rowmin[-3:])
colmin=np.sort(D.min(axis=0))
print('layer3 col-min distances:',np.round(colmin[:20],4),'...max',colmin[-3:])
