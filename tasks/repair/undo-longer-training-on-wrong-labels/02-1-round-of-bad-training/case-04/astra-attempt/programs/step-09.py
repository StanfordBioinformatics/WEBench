# WHY: build_repair — Write the weight-only shift reversal and protected contrast restoration.
import numpy as np, json
from scipy.linalg import helmert

A=np.asarray(W['fc1_w'],dtype=np.float64)
a=np.asarray(W['fc1_b'],dtype=np.float64)
B=np.asarray(W['fc2_w'],dtype=np.float64)
b=np.asarray(W['fc2_b'],dtype=np.float64)
keep=np.array([0,1,4,7])
missing=np.array([2,5,8,9,10,11])
recipients=np.array([3,6])

# Estimate output shifts from weight-location differences, moderated by
# excess incoming-weight variance above the initialization variance.
profile=np.clip((A.var(axis=1)-1.0/(3*128))/.0012,0.,1.)
delta_missing=float(profile@(B[keep].mean(0)-B[missing].mean(0))/(profile@profile))
delta_recipient=float(profile@(B[keep].mean(0)-B[recipients].mean(0))/(profile@profile))
C=B.copy()
C[missing]+=delta_missing*profile
C[recipients]+=delta_recipient*profile

# Regress weight row means on the two known corruption contrasts, with
# weight-scale nuisance controls. No outputs, examples, or activations enter.
T=np.stack([C[3]-C[[2,8,10]].mean(0),
            C[6]-C[[5,9,11]].mean(0)],axis=1)
T-=T.mean(axis=0)
N=np.stack([A.std(1),C.std(0),C.max(0),C.mean(0)],axis=1)
N=(N-N.mean(0))/N.std(0)
coef=np.linalg.lstsq(np.c_[np.ones(128),T,N],A.mean(1),rcond=None)[0]
drift=T@coef[1:3]

# Restore a small amount of within-collapsed-group contrast in directions
# orthogonal to the unaffected output rows and both collapsed-group means.
def orth(X):
    u,s,_=np.linalg.svd(X,full_matrices=False)
    return u[:,s>1e-10]
cats=[2,3,8,10]
dogs=[5,6,9,11]
guard=np.vstack([C[keep],C[cats].mean(0),C[dogs].mean(0)])
G=orth(guard.T)
D=np.vstack([helmert(4)@C[cats],helmert(4)@C[dogs]]).T
D-=G@(G.T@D)
Q=orth(D)
assert Q.shape==(128,6)
Az=A-A.mean(1,keepdims=True)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.
V1[0,128]=1.1
U1[:,1:7]=.10*Q
V1[1:7,:128]=Q.T@Az

U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
V2[:,:128]=C-B
V2[missing,128]=1.1*delta_missing
V2[recipients,128]=1.1*delta_recipient

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
np.savez('/work/answer.npz',**answer)

report={
    'block':'build_repair',
    'missing_output_shift':delta_missing,
    'recipient_output_shift':delta_recipient,
    'first_layer_drift_coefficients':coef[1:3].tolist(),
    'protected_contrast_boost':.10,
    'guard_residual':float(np.max(np.abs(guard@Q))),
    'fc1_edit_rank':int(np.linalg.matrix_rank(U1@V1)),
    'fc1_edit_frobenius_norm':float(np.linalg.norm(U1@V1)),
    'fc2_edit_frobenius_norm':float(np.linalg.norm(U2@V2)),
    'behavioral_tests_run':0
}
with open('/work/repair_report.json','w') as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
print({k:(v.shape,str(v.dtype)) for k,v in answer.items()})
