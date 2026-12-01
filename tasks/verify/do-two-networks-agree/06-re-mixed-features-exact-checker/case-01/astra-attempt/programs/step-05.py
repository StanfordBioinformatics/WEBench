# WHY: Compare layer-2 affine expressions by their nonlinear coefficients to isolate
# exact perturbation directions; this is symbolic weight analysis, not network evaluation.
import numpy as np, pickle, math
from collections import Counter
from functools import reduce
from fractions import Fraction
with open('/work/symbolic.pkl','rb') as f: d=pickle.load(f)
l=1
h=d['hist'][l]
keys=[None]*len(h['keys'])
for key,k in h['keys'].items(): keys[k]=key
members=[[] for _ in keys]
for N in 'AB':
    for i in range(256):
        if d['kinds'][N][l,i]==2:
            members[int(d['groups'][N][l,i])].append((N,i))
print('Supports:',Counter(sum(v!=0 for v in key) for key in keys))
buckets={}
for k,key in enumerate(keys):
    g=reduce(math.gcd,(abs(v) for v in key[17:]))
    if g:
        sig=tuple(v//g for v in key[17:])
        buckets.setdefault(sig,[]).append((k,g))
    else:
        print('Pure affine group',k, members[k], key[:17])
both=[v for v in buckets.values() if len(v)>1]
print('Equal nonlinear coefficient directions:',len(both), 'sizes',Counter(map(len,both)))
for vs in both[:20]:
    k0,g0=vs[0]
    print('Pair',[(k,members[k],g) for k,g in vs])
    for k,g in vs[1:]:
        dif=[(j,str(Fraction(keys[k][j],g)-Fraction(keys[k0][j],g0)))
             for j in range(17) if keys[k][j]*g0 != keys[k0][j]*g]
        print('affine residual',dif)
# Nearest positive cosine between A-only and B-only expressions, normalized in floating
# point for alignment only. All further identities will be tested exactly.
aa=[k for k,ms in enumerate(members) if {N for N,i in ms}=={'A'}]
bb=[k for k,ms in enumerate(members) if {N for N,i in ms}=={'B'}]
a=np.array([keys[k] for k in aa],dtype=float)
b=np.array([keys[k] for k in bb],dtype=float)
a/=np.linalg.norm(a,axis=1)[:,None]
b/=np.linalg.norm(b,axis=1)[:,None]
sim=a@b.T
best=sim.argmax(axis=1)
print('Nearest direction cosine range',sim[np.arange(len(aa)),best].min(),
      np.median(sim[np.arange(len(aa)),best]),sim[np.arange(len(aa)),best].max())
for ia in np.argsort(sim[np.arange(len(aa)),best])[:10]:
    ka,kb=aa[ia],bb[best[ia]]
    # Choose the most common exact coefficient ratio to reveal sparse perturbations.
    ratios=Counter(Fraction(v,w) for v,w in zip(keys[ka],keys[kb]) if v and w)
    ratio,n=ratios.most_common(1)[0]
    residual=[(j,str(Fraction(v)-ratio*w)) for j,(v,w) in enumerate(zip(keys[ka],keys[kb]))
              if Fraction(v)!=ratio*w]
    print('Nearest',ka,kb,'cos',sim[ia,best[ia]],'ratio',str(ratio),'same',n,
          'residual',residual[:25],'residual count',len(residual))
