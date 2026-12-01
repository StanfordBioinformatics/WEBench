# WHY: Final construction of the weight-moment repair, with rank and finite-value checks only.
import json
import numpy as np

W=np.load('/work/original.npz')
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
M=W['mislabel_matrix']
targets=np.flatnonzero(M.sum(axis=0)>0)
suppressed=np.flatnonzero(M.sum(axis=1)>0)
assert len(targets)==3 and len(suppressed)==9

r=A.mean(axis=1)
incoming_norm=np.linalg.norm(A-r[:,None],axis=1)
outgoing_norm=np.linalg.norm(B,axis=0)
d=B[targets].mean(axis=0)-B[suppressed].mean(axis=0)
m=B.mean(axis=0)

# Moment model:
# d = healthy contrast + q
# m = healthy class-null component - lambda*q.
# The initialization variance supplies a regularizing noise scale.
initial_variance=1.0/(3.0*128.0)
vd=np.var(d); vm=np.var(m)
cdm=np.mean((d-d.mean())*(m-m.mean()))
lam=float(np.clip((vm-initial_variance/12.0)/(-cdm),0.25,0.60))
vq=float(-cdm/lam)
cov=np.array([[vd,cdm],[cdm,vm]],dtype=np.float64)
gain=np.array([vq,-lam*vq])@np.linalg.inv(cov)
q=d.mean()+gain@np.stack([d-d.mean(),m-m.mean()])

# Parameter-statistic gate protects weakly trained, negatively shifted rows.
gate=np.maximum.reduce([
    np.clip((incoming_norm-0.62)/0.10,0.0,1.0),
    np.clip((outgoing_norm-0.20)/0.08,0.0,1.0),
    np.clip((r+0.02)/0.02,0.0,1.0)
])
q=np.maximum(q,0.0)*gate
q*=d.mean()/q.mean()

denominator=vd-0.5*vq
alpha=float(np.mean((r-r.mean())*(d-d.mean()))/denominator)
beta=float(np.mean((b-b.mean())*(d-d.mean()))/denominator)
shift=gate*(d-0.5*q)
output_bias_shift=float(2.0*d.mean())

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=-alpha*shift
V1[:128,0]=1.0
V1[128,0]=beta/alpha

# Use a zero-sum output contrast: a common logit shift is unnecessary.
contrast=np.full(12,-0.25,dtype=np.float64)
contrast[targets]=0.75
U2[:,0]=-contrast
V2[:128,0]=q
V2[128,0]=output_bias_shift

arrays=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in arrays.values())
assert sum(x.size for x in arrays.values())==4776
delta1=U1@V1.T
delta2=U2@V2.T
assert np.linalg.matrix_rank(delta1)==1
assert np.linalg.matrix_rank(delta2)==1
assert np.allclose(delta2.sum(axis=0),0.0,atol=1e-14)
np.savez('/work/answer.npz',**arrays)

stats=dict(
    alpha=alpha,beta=beta,lambda_=lam,
    output_shift_mean=float(q.mean()),
    output_shift_std=float(q.std()),
    output_bias_shift=output_bias_shift,
    gate_mean=float(gate.mean()),
    fc1_edit_norm=float(np.linalg.norm(delta1)),
    fc2_edit_norm=float(np.linalg.norm(delta2)),
    ranks=[1,1],
    network_executions=0
)
with open('/work/repair_design.json','w') as f:
    json.dump(stats,f,indent=2)
print(json.dumps(stats,indent=2))
print("Saved /work/answer.npz; only fc1/fc2 edit factors are submitted.")
