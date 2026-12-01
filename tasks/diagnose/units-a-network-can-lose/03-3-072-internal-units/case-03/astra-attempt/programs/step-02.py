# WHY: Derive global affine bounds and exact proportional groups from weights, not point evaluations.
import numpy as np
from collections import defaultdict
D=np.load('/work/source_arrays.npz')
A,b,C,d,v,lo,hi=[D[k] for k in ['W1','b1','W2','b2','W3','lo','hi']]
L=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
U=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
dead=U<=0; active=L>=0; amb=~(dead|active)
print('first layer dead, active, ambiguous',dead.sum(),active.sum(),amb.sum())
for name,sel in [('dead',dead),('active',active),('ambiguous',amb)]:
    print(name, np.flatnonzero(sel).tolist()[:160])
print('L quantiles',np.quantile(L,[0,.1,.25,.5,.75,.9,1]))
print('U quantiles',np.quantile(U,[0,.1,.25,.5,.75,.9,1]))
E=np.c_[A,b]
groups=defaultdict(list)
scale=np.max(np.abs(E),axis=1)
for i in range(len(E)):
    groups[tuple(E[i]/scale[i])].append(i)
glist=list(groups.values())
print('positive projective group sizes',np.unique([len(g) for g in glist],return_counts=True))
print('duplicate groups', [g for g in glist if len(g)>1][:60])
groupspm=defaultdict(list)
for i in range(len(E)):
    nz=np.flatnonzero(E[i])
    groupspm[tuple(E[i]/E[i,nz[0]])].append(i)
print('signed projective group sizes',np.unique([len(g) for g in groupspm.values()],return_counts=True))
print('b1 unique',np.unique(b,return_counts=True))
# Canonical basis: the 13 affine coordinates plus one ReLU per ambiguous positive-ray group.
ag=[g for g in glist if amb[g[0]]]
Q=np.zeros((1536,13+len(ag)))
Q[:,:13]=C[:,active]@E[active]
Q[:,12]+=d
for j,g in enumerate(ag):
    Q[:,13+j]=C[:,g]@scale[g]
print('effective shape',Q.shape,'nnz',np.count_nonzero(Q))
print('effective row nonlinear nnz',np.unique(np.count_nonzero(Q[:,13:],axis=1),return_counts=True))
print('effective affine nonzero rows',np.count_nonzero(np.any(Q[:,:13]!=0,axis=1)))
print('W2 magnitude quantiles',np.quantile(np.abs(C),[.1,.5,.9,.99,1]))
np.savez('/work/analysis1.npz',L=L,U=U,dead=dead,active=active,amb=amb,Q=Q,scale=scale,
         reps=np.array([g[0] for g in ag]))
import json
json.dump({'positive_groups':glist,'signed_groups':list(groupspm.values()),'amb_groups':ag},open('/work/groups.json','w'))
