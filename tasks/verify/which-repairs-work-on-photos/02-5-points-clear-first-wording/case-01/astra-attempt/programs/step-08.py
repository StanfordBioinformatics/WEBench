# WHY: Use a parameter column consistent with pure AdamW decay to infer the scale of a truncated weight rollback.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=(B+E[5]/.8).astype(np.float32)
fac=np.float32(1-1e-3*5e-4)
x=H2[:,64].copy()
for _ in range(784): x*=fac
print('fc2 dead-column forward decay error',np.max(np.abs(x.astype(float)-B[:,64])))
print('fc2 recovered dead column',H2[:,64])
print('fc2 source dead column',B[:,64])
r=A[64].astype(np.float32).copy()
for _ in range(784): r=(r/fac).astype(np.float32)
delta=r.astype(float)-A[64]
x=r.copy()
for _ in range(784): x*=fac
print('fc1 row inverse-decay check',np.max(np.abs(x.astype(float)-A[64])))
u,s,v=np.linalg.svd(D[5],full_matrices=False)
v=v[:12]
p=(delta@v.T)@v
t=np.vdot(p,D[5,64])/np.vdot(p,p)
print('D5 row64 norm',np.linalg.norm(D[5,64]),'full decay delta norm',np.linalg.norm(delta))
print('scale from row64',t,'relative residual',np.linalg.norm(D[5,64]-t*p)/np.linalg.norm(D[5,64]))
for j in range(10):
    print(j,'row64 delta norm',np.linalg.norm(D[j,64]))
np.savez('/work/restored_weights.npz', fc2_healthy=H2.astype(float), fc1_decay_row=r.astype(float), decay_delta=delta)
