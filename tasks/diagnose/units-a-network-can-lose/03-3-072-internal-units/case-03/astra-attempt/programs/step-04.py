# WHY: Find algebraic proportionalities, cancellation candidates, and sign patterns solely from weights.
import numpy as np, json
from collections import defaultdict
D=np.load('/work/source_arrays.npz'); T=np.load('/work/canonical.npz')
C=D['W2']; d=D['b2']; v=D['W3'].ravel()
Q=np.c_[T['Qn'],T['Qa']]
def group_rays(M, signed=False):
    # Exact integral primitive rows.
    p=next(p for p in range(30) if np.all(M*2**p==np.rint(M*2**p)))
    I=np.rint(M*2**p).astype(np.int64)
    groups=defaultdict(list)
    for i,r in enumerate(I):
        nz=np.flatnonzero(r)
        if len(nz)==0:
            key=('zero',)
        else:
            g=np.gcd.reduce(np.abs(r))
            if signed: g*=np.sign(r[nz[0]])
            key=(r//g).tobytes()
        groups[key].append(i)
    return list(groups.values())
qg=group_rays(Q)
rawg=group_rays(np.c_[C,d])
print('effective row duplicate groups',[g for g in qg if len(g)>1])
print('raw row duplicate groups',[g for g in rawg if len(g)>1])
print('signed effective row duplicate groups',[g for g in group_rays(Q,True) if len(g)>1])
pairs2=[]
for g in qg:
    for ii,i in enumerate(g):
        for j in g[ii+1:]:
            if np.array_equal(v[i]*Q[i], -v[j]*Q[j]):
                pairs2.append([i,j])
print('exact second output-cancelling pairs',pairs2)
for name,M in [('raw',C),('nonlinear',T['Qn'])]:
    neg=np.sum(M<0,axis=1);pos=np.sum(M>0,axis=1)
    print(name,'min positive',sorted(zip(pos.tolist(),range(1536)))[:35])
    print(name,'min negative',sorted(zip(neg.tolist(),range(1536)))[:20])
# Direct first pair cancellations restricted to equal positive-ray activations.
E=np.c_[D['W1'],D['b1']]
pg=json.load(open('/work/groups.json'))['positive_groups']
pairs1=[]
for g in pg:
    for k,i in enumerate(g):
        for j in g[k+1:]:
            r=E[j,np.flatnonzero(E[i])[0]]/E[i,np.flatnonzero(E[i])[0]]
            if np.all(C[:,i]+r*C[:,j]==0): pairs1.append([i,j])
print('direct silent first pairs',pairs1)
print('outgoing column signed duplicate groups',[g for g in group_rays(C.T,True) if len(g)>1])
print('column norms min',sorted(zip(np.linalg.norm(C,axis=0).tolist(),range(1536)))[:40])
np.savez('/work/structural.npz',pairs1=np.array(pairs1,dtype=int).reshape(-1,2),pairs2=np.array(pairs2,dtype=int).reshape(-1,2))
json.dump({'qgroups':qg,'rawgroups':rawg},open('/work/row_groups.json','w'))
