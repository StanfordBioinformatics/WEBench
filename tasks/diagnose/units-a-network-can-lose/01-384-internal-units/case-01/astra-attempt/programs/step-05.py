# WHY: Inspect exact second-layer functional identities and first-layer cancellation candidates from weights.
import numpy as np
from collections import defaultdict
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
C=K['C']; E=K['E']; V=D['W2']; q=D['W3'][0]
R=np.c_[C,E]
groups=[]; seen=set()
for i in range(192):
    if i in seen: continue
    k=np.flatnonzero(R[i])[0]; ls=[]
    for j in range(i,192):
        r=R[j,k]/R[i,k]
        if r!=0 and np.array_equal(R[j],r*R[i]):
            ls.append((j,float(r),float(q[j]))); seen.add(j)
    if len(ls)>1: groups.append(ls)
print('second canonical proportional groups',groups)
print('constant or nonpositive-coefficient rows',[(j,int(np.count_nonzero(C[j]>0)),float(D['b2'][j])) for j in range(192) if np.count_nonzero(C[j]>0)<15])
print('bias sorted', sorted(enumerate(D['b2']),key=lambda z:z[1])[:40])
print('raw column cancellation pairs within matching same-sign first activations')
pairs=[]
for i in range(192):
    for j in range(i+1,192):
        if K['gid'][i]==K['gid'][j] and K['scales'][i]*K['scales'][j]>0:
            r=K['scales'][j]/K['scales'][i]
            v=V[:,i]+r*V[:,j]
            pairs.append((i,j,float(r),int(np.count_nonzero(v)),float(np.max(abs(v)))))
print(pairs)
print('W2 value distribution',np.unique(V,return_counts=True))
