# WHY: Same weight-only comparison, fixed key handling (const is a string). The goal is to see
# whether the A-only and B-only layer-2 groups pair up with small exact differences (which would
# suggest a rescaling family) or are unrelated (which would suggest case D).
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']
NX=16
def collect(net,l):
    out={}
    for i in range(256):
        if kinds[net][l][i]==2:
            g=groups[net][l][i]
            if g in out: continue
            out[g]=exprs[net][l][i]
    return out
GA=collect('A',1); GB=collect('B',1)
onlyA=sorted([g for g in GA if g not in GB])
onlyB=sorted([g for g in GB if g not in GA])
def norm(e):
    m=max(abs(v) for v in e.values())
    return {k:v/m for k,v in e.items()}
nA={g:norm(GA[g]) for g in onlyA}; nB={h:norm(GB[h]) for h in onlyB}
dists=[]
for g in onlyA:
    row=[]
    for h in onlyB:
        keys=set(nA[g])|set(nB[h])
        diff=sum(abs(nA[g].get(k,F(0))-nB[h].get(k,F(0))) for k in keys)
        row.append(float(diff))
    dists.append(row)
D=np.array(dists)
print('distance matrix',D.shape)
i_min=np.unravel_index(np.argmin(D),D.shape)
print('min distance',D[i_min],'at',onlyA[i_min[0]],onlyB[i_min[1]])
i_max=np.unravel_index(np.argmax(D),D.shape)
print('max distance',D[i_max])
print('row min dists sorted:',np.sort(D.min(axis=1))[:10])
print('all row-min dists:',np.round(np.sort(D.min(axis=1)),4))
print('all col-min dists:',np.round(np.sort(D.min(axis=0)),4))
# print the closest pair fully
g=onlyA[i_min[0]]; h=onlyB[i_min[1]]
print('--- closest pair')
print('A group',g,{k:str(v) for k,v in sorted(nA[g].items(),key=lambda t:str(t[0]))})
print('B group',h,{k:str(v) for k,v in sorted(nB[h].items(),key=lambda t:str(t[0]))})
