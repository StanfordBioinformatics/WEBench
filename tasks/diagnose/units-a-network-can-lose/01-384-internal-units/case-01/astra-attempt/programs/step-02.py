# WHY: Compute analytic first-layer box bounds and exact proportionality of affine forms.
import numpy as np
from collections import defaultdict
D=np.load('/work/source_weights.npz')
A=D['W1']; b=D['b1']; V=D['W2']; c=D['b2']; q=D['W3'][0]
lo=D['lo']; hi=D['hi']
L=b+np.maximum(A,0)@lo+np.minimum(A,0)@hi
U=b+np.maximum(A,0)@hi+np.minimum(A,0)@lo
dead=np.flatnonzero(U<=0); active=np.flatnonzero(L>=0); mixed=np.flatnonzero((L<0)&(U>0))
print('L1 dead',dead.tolist())
print('L1 always active',active.tolist())
print('L1 mixed',mixed.tolist())
G=defaultdict(list)
F=np.c_[A,b]
for i,row in enumerate(F):
    nz=np.flatnonzero(row)
    if len(nz):
        scale=row[nz[0]]
        key=tuple(row/scale)
    else: scale=0; key=tuple(row)
    G[key].append((i,scale))
print('shared hyperplanes', [v for v in G.values() if len(v)>1])
print('W3',q.tolist())
print('first bounds',list(zip(range(192),L,U)))
print('zero columns', np.flatnonzero(np.all(V==0,axis=0)).tolist())
print('zero rows', np.flatnonzero(np.all(V==0,axis=1)).tolist())
np.savez('/work/first_bounds.npz',L=L,U=U)
