# WHY: Weight-only exact algebra (allowed): pair A and B layer-2 units by nearest normalized
# expression (Hungarian assignment on exact L1 distance), then examine the difference vectors
# of paired units for a common factor structure (e.g. all differences proportional to a few
# common directions in the layer-1 variable space). This reveals the perturbation mechanism and
# where the divergence concentrates.
import numpy as np, pickle
from fractions import Fraction as F
from scipy.optimize import linear_sum_assignment
d0=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d0['exprs']; kinds=d0['kinds']; groups=d0['groups']
EA=exprs['A'][1]; EB=exprs['B'][1]
def norm(e):
    m=max(abs(v) for v in e.values())
    return {k:v/m for k,v in e.items()}
nA=[norm(e) for e in EA]; nB=[norm(e) for e in EB]
keys=[set(a)|set(b) for a,b in zip(nA,nB)]
D=np.zeros((256,256))
for i in range(256):
    ei=nA[i]
    for j in range(256):
        ej=nB[j]
        s=0.0
        for k,v in ei.items():
            w=ej.get(k)
            if w is None: s+=abs(float(v))
            else: s+=abs(float(v-w))
        for k,v in ej.items():
            if k not in ei: s+=abs(float(v))
        D[i,j]=s
ri,ci=linear_sum_assignment(D)
print('assignment total distance',D[ri,ci].sum(),'max pair dist',D[ri,ci].max())
diffs={}
for i,j in zip(ri,ci):
    keys=set(EA[i])|set(EB[j])
    dd={k:EB[j].get(k,F(0))-EA[i].get(k,F(0)) for k in keys}
    dd={k:v for k,v in dd.items() if v!=0}
    if dd: diffs[i]=(j,dd)
print('pairs with nonzero diff:',len(diffs))
# factor out common scale: express each diff in units of its min nonzero |value|, check integrality
rows=[]
for i,(j,dd) in diffs.items():
    vals=[abs(v) for v in dd.values()]
    m=min(vals)
    scaled={k:v/m for k,v in dd.items()}
    integ=all(F(v).denominator==1 for v in scaled.values())
    rows.append((i,j,float(m),integ,sorted(set(F(v).denominator for v in scaled.values()))))
print('sample rows (i,j,minval,integral,denominators):')
for r in rows[:12]: print(r)
pickle.dump({'pairs':{int(i):int(j) for i,j in zip(ri,ci)},
             'diffs':{int(i):{str(k):str(v) for k,v in dd.items()} for i,(j,dd) in diffs.items()}},
            open('/work/pairs4.pkl','wb'))
