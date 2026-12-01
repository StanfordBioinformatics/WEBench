# WHY: Write the analytically derived low-rank repair, using only supplied weight statistics.
import numpy as np
import json

z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=[1,7,11]

T=np.zeros((12,3),dtype=np.float64)
for k,(group,target) in enumerate(zip(groups,targets)):
    T[group,k]=-1/3
    T[target,k]=1
t=T.mean(axis=1)

m=A.mean(axis=1)
mc=m-m.mean()
D=B.T@T
Dc=D-D.mean(axis=0)
C=Dc.T@Dc
p=Dc.T@mc
r=mc@mc

# Exchangeability-based weight moments: independent group contrasts,
# and target-contrast variance estimated from removed-name contrasts.
prior=0.
for group,target in zip(groups,targets):
    inds=[i for i in group if i!=target]
    R=B[inds]-B[inds].mean(axis=0)
    R-=R.mean(axis=1,keepdims=True)
    prior+=(4/3)*(R*R).sum()/2
cross=(C.sum()-np.trace(C))/2
excess=np.trace(C)-prior
moment=(cross+excess)/2
disc=(2*p.sum())**2-12*r*moment
assert disc>0 and r>0
gamma=(2*p.sum()-np.sqrt(disc))/(6*r)

offset=float(D.mean())
s=offset+gamma*mc
d=Dc.mean(axis=1)-gamma*mc
beta=float(d@mc/(d@d))
beta_bias=float(d@(a-a.mean())/(d@d))

# fc1: remove the corruption-correlated common-input component.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-d
V1[:128,0]=beta
V1[128,0]=beta_bias

# fc2: reverse the shared retained-name versus removed-name drift.
# The output-bias correction uses the same estimated uniform shift;
# this preserves the individual bias differences rather than equalizing them.
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-t/(t@t)
V2[:128,0]=s
V2[128,0]=offset

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/answer.npz',**answer)

Aaug=np.column_stack([A,a]); Baug=np.column_stack([B,b])
E1=U1@V1.T; E2=U2@V2.T
Ar=Aaug+E1; Br=Baug+E2
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    print(name,x.shape,str(x.dtype),'norm',float(np.linalg.norm(x)))
assert sum(x.size for x in answer.values())==4776
assert np.linalg.matrix_rank(E1)<=12 and np.linalg.matrix_rank(E2)<=12
print('edit ranks',np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print('edit norms',np.linalg.norm(E1),np.linalg.norm(E2))
print('parameters',dict(gamma=float(gamma),offset=offset,beta=beta,beta_bias=beta_bias))
print('repaired output-contrast mean',float((Br[:,:128].T@t).mean()))
print('repaired weight-mean/contrast inner product',
      float((Br[:,:128].T@t)@(Ar[:,:128].mean(axis=1)-m.mean())))
print('repaired bias/contrast inner product',
      float((Br[:,:128].T@t)@(Ar[:,128]-a.mean())))
print('all repaired head entries finite',bool(np.isfinite(Ar).all() and np.isfinite(Br).all()))
with open('/work/repair_design.json','w') as f:
    json.dump(dict(gamma=float(gamma),offset=offset,beta=beta,beta_bias=beta_bias,
                   method='Joint weight-moment relabelling-drift removal',
                   network_passes_used=0),f,indent=2)
