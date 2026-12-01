# WHY: BUILD_REPAIR — construct the submission from weight-only drift estimates; no network evaluations or behavioral fitting.
import json
import numpy as np

d=np.load("/work/head.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
un=np.array([0,3,6,7])
removed=np.array([1,2,4,8,10,11])
recipients=np.array([5,9])

# Separate dominant shared weight geometry from the common-input direction.
m=A.mean(axis=1)
Ac=A-m[:,None]
u,s,vt=np.linalg.svd(Ac,full_matrices=False)
k=8
n=np.linalg.norm(Ac,axis=1)
n-=n.mean()

# Bounded recipient-versus-donor weight contrasts model recent Adam drift.
Bc=B-B.mean(axis=1,keepdims=True)
D=np.stack([
    Bc[5]-Bc[[1,2,11]].mean(axis=0),
    Bc[9]-Bc[[4,8,10]].mean(axis=0)
],axis=1)
F=0.1*np.tanh(D/0.1)
F-=F.mean(axis=0)
controls=np.column_stack([np.ones(128),u[:,:k],n])
q=np.linalg.qr(controls,mode="reduced")[0]
Fr=F-q@(q.T@F)
mr=m-q@(q.T@m)
coef=np.linalg.lstsq(Fr,mr,rcond=None)[0]
drift=F@coef

# Two weight-only calibrations of the output-row offsets.
raw_fit=np.linalg.lstsq(
    np.column_stack([np.ones(len(un)),B[un].var(axis=1)]),
    B[un].mean(axis=1),rcond=None)[0]
raw_shift=np.column_stack([np.ones(12),B.var(axis=1)])@raw_fit-B.mean(axis=1)

weight_fit=np.linalg.lstsq(controls,B.T,rcond=None)[0]
intercepts=weight_fit[0]
semantic_strength=np.sum((B@u[:,:k])**2,axis=1)
residual_fit=np.linalg.lstsq(
    np.column_stack([np.ones(len(un)),semantic_strength[un]]),
    intercepts[un],rcond=None)[0]
residual_shift=np.column_stack([np.ones(12),semantic_strength])@residual_fit-intercepts
combined=(raw_shift+residual_shift)/2

offset=np.zeros(12,dtype=np.float64)
common_removed=float(combined[removed].mean())
offset[removed]=0.75*common_removed+0.25*combined[removed]
offset[recipients]=combined[recipients]

# Each edit has rank at most one, padded to the required rank-12 factors.
bias_ratio=1.25
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.0
V1[0,128]=bias_ratio

U2=np.eye(12,dtype=np.float64)
V2=offset[:,None]*np.r_[np.ones(128),bias_ratio][None,:]
V2=np.asarray(V2,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)

report={
    "method":"Weight-only shared-drift reversal, no forward evaluations",
    "shared_rank":k,
    "contrast_coefficients":coef.tolist(),
    "fc1_drift_std":float(drift.std()),
    "fc1_drift_range":[float(drift.min()),float(drift.max())],
    "output_offsets":offset.tolist(),
    "raw_output_offset_estimates":raw_shift.tolist(),
    "residual_output_offset_estimates":residual_shift.tolist(),
    "bias_ratio":bias_ratio,
    "accuracy_tests_run":False
}
with open("/work/repair_design.json","w") as f:
    json.dump(report,f,indent=2)

np.set_printoptions(precision=8,suppress=True)
print("First-layer contrast coefficients:",coef)
print("First-layer drift std and range:",drift.std(),drift.min(),drift.max())
print("Output offsets:",offset)
print("Edit Frobenius norms:",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("Factor shapes:",{name:x.shape for name,x in answer.items()})
print("Saved /work/answer.npz and /work/repair_design.json")
