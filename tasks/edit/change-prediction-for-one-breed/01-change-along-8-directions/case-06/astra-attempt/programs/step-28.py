# WHY: Construct a fixed analytic, moment-based rank-one edit; no regression, behavioral objective, or network evaluation is used.
import numpy as np, json
D=np.load('/work/measured.npz')
G0=D['G']; breeds=D['breeds'].astype(int)
Ga=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__features'] for p in range(4,25)])
meta=np.load('/work/aug_meta.npy')
G=np.concatenate([G0,Ga])
ids=np.concatenate([np.arange(36),meta[:,0]])
labels=breeds[ids]
mu=np.array([G[labels==k].mean(axis=0) for k in range(16)])
cov_b=np.array([
    (G[labels==k]-mu[k]).T@(G[labels==k]-mu[k])/np.sum(labels==k)
    for k in range(16)
])
grand=mu.mean(axis=0)
C=cov_b.mean(axis=0)+(mu-grand).T@(mu-grand)/16
tau=np.trace(C)/128
target=mu[9]
protected=np.delete(mu,9,axis=0).mean(axis=0)
delta=target-protected
r=np.linalg.solve(C+tau*np.eye(128),delta)
q=r/(delta@r)
offset=-q@protected-0.5
head=np.load('/work/head.npz')
A=head['fc1_w']; a=head['fc1_b']; B=head['fc2_w']
d=B[1]-B[2]
eligible=np.flatnonzero((B[1]>B[0])&(B[1]>B[2])&(B[1]>B[3]))
leakage=np.sqrt((B[1]-B[0])**2+(B[1]-B[3])**2)
j=int(eligible[np.argmin(leakage[eligible]/d[eligible])])
gain=64.0/d[j]
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
U[j,0]=1.0
V[0,:128]=gain*q-A[j]
V[0,128]=gain*offset-a[j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design_moments.npz',means=mu,covariances=cov_b,pooled_cov=C,
         target_direction=q,offset=offset,row=j,gain=gain)
description=dict(mechanism='one-row centered covariance-preconditioned mean-direction relay',
                 row=j,threshold=0.5,source_margin_gain=64.0,
                 ridge=float(tau),rank=1)
open('/work/design.json','w').write(json.dumps(description,indent=2))
print(description)
print('Selected output column:',B[:,j])
print('Factor maximum magnitudes:',np.abs(U).max(),np.abs(V).max())
print('Moment-only diagnostics: breed, centered coordinate mean, coordinate standard deviation')
for k in range(16):
    print(k,round(float(q@(mu[k]-protected)),3),
          round(float(np.sqrt(max(0,q@cov_b[k]@q))),3))
print('No individual feature vectors were propagated through the edited head.')
