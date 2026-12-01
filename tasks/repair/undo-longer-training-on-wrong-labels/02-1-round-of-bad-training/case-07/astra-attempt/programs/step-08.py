# WHY: Construct the repair from weight-only contrast and moment estimates, then audit its rank, size, and finiteness.
import numpy as np
import json
D=np.load('/work/weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=np.array([1,2,7,10])
S=np.array([0,4,5,6,8,11])
T=np.array([3,9])

# Common FC1 displacement associated with the two known relabelling contrasts.
Bc=B-B.mean(axis=1,keepdims=True)
C=np.stack([
    Bc[[4,8,11]].mean(axis=0)-Bc[3],
    Bc[[0,5,6]].mean(axis=0)-Bc[9]
],axis=1)
Z=np.c_[np.ones(128), B.mean(axis=0), np.linalg.norm(Bc,axis=0)]
F=np.c_[Z,C]
coef=np.linalg.lstsq(F,A.mean(axis=1),rcond=None)[0]
common=-C@coef[-2:]

# Modest restoration of the six within-group class-contrast directions.
P=np.zeros((12,12),dtype=np.float64)
for inds in [[3,4,8,11],[0,5,6,9]]:
    P[np.ix_(inds,inds)]=np.eye(4)-np.ones((4,4))/4
_,contrast_sv,Vh=np.linalg.svd(P@Bc,full_matrices=False)
Q=Vh[:6].T
Ac=A-A.mean(axis=1,keepdims=True)
expansion=0.10

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=common
V1[0,:]=1.0
U1[:,1:7]=expansion*Q
V1[1:7,:128]=Q.T@Ac

# Restore output-row location using unaffected rows as weight-distribution controls.
mean=B.mean(axis=1)
sd=B.std(axis=1)
predictions=[]
moment_coefficients=[]
for power in [1,2]:
    X=np.c_[np.ones(12),sd**power]
    c=np.linalg.lstsq(X[N],mean[N],rcond=None)[0]
    moment_coefficients.append(c.tolist())
    predictions.append(X@c)
shift=np.mean(predictions,axis=0)-mean
shift[N]=0.0
assert np.all(shift[S]>0) and np.all(shift[T]<0)
U2=np.eye(12,dtype=np.float64)
V2=np.repeat(shift[:,None],129,axis=1).astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for key,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)

dA=U1@V1
dB=U2@V2
audit={
    "design":"weight-only common-mode reversal, 10% within-group contrast expansion, unaffected-anchored output moment calibration",
    "fc1_contrast_coefficients":coef[-2:].tolist(),
    "fc1_common_shift_rms":float(np.sqrt(np.mean(common**2))),
    "fc1_expansion":expansion,
    "fc2_moment_coefficients":moment_coefficients,
    "fc2_row_shifts":shift.tolist(),
    "edit_norms":[float(np.linalg.norm(dA)),float(np.linalg.norm(dB))],
    "edit_ranks":[int(np.linalg.matrix_rank(dA,tol=1e-10)),int(np.linalg.matrix_rank(dB,tol=1e-10))],
    "network_evaluations":0,
}
with open('/work/repair_design.json','w') as f:
    json.dump(audit,f,indent=2)
print("construction_and_weight_audit")
print(json.dumps(audit,indent=2))
print("max edit entries",np.max(np.abs(dA)),np.max(np.abs(dB)))
print("unaffected FC2 edits exactly zero:",np.array_equal(dB[N],np.zeros((4,129))))
print("saved /work/answer.npz")
