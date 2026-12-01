# WHY: Construct the final low-rank repair from the measured weight-space nuisance direction and class-group geometry.
import numpy as np
from scipy.optimize import brentq
import json

D=np.load('/work/supplied.npz')
A=np.c_[D['fc1_w'],D['fc1_b']].astype(np.float64)
B=np.c_[D['fc2_w'],D['fc2_b']].astype(np.float64)
G=np.array([[0,1,3,6],[2,7,8,10],[5,9,11,4]])
L=G[:,:3].ravel()
K=G[:,-1]
status=np.full(12,-0.25,dtype=np.float64)
status[K]=0.75

# Estimate nonnegative generic suppression loadings from weights.
d=B[K].mean(axis=0)-B[L].mean(axis=0)
rowmean=A[:,:128].mean(axis=1)
extreme=np.argsort(d[:128])[-3:]
mask=np.ones(128,dtype=bool)
mask[extreme]=False
X=np.c_[np.ones(128),rowmean]
coef=np.linalg.lstsq(X[mask],d[:128][mask],rcond=None)[0]
slope=float(coef[1])

def loadings(intercept):
    z=np.maximum(0.0,intercept+slope*rowmean)
    z[extreme]=d[extreme]
    return z

# Preserve the measured mean shift while imposing nonnegative nuisance loadings.
intercept=brentq(lambda a:loadings(a).mean()-d[:128].mean(),-2.0,2.0)
s=loadings(intercept)
u=s/np.linalg.norm(s)

# Conservative rank-one fc1 edit. Remaining factor columns are zero.
fc1_fraction=0.65
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-fc1_fraction*u
V1[:,0]=u@A
Anew=A+U1@V1.T

# Centering all logits is a gauge change. Remove sensitivity to the nuisance direction.
F=B-B.mean(axis=0,keepdims=True)
F[:,:128]-=np.outer(F[:,:128]@u,u)
F[:,-1]-=status*d[-1]

# Retain half of the remaining, weakly aligned status contrast.
residual_fraction=0.5
remaining=F[K].mean(axis=0)-F[L].mean(axis=0)
F-=np.outer(status,(1.0-residual_fraction)*remaining)

# Conservatively balance target-vs-lost contrasts, preserving each group's mean
# and all pairwise contrasts among its three merged-away rows.
balance_factors=[]
group_means_before=np.array([F[g].mean(axis=0) for g in G])
for g in G:
    lost=g[:3]
    target=g[-1]
    ml=F[lost].mean(axis=0)
    contrasts=F[lost]-ml
    target_contrast=F[target]-ml
    rms=np.sqrt(np.mean(np.sum(contrasts[:,:128]**2,axis=1)))
    norm=np.linalg.norm(target_contrast[:128])
    full_balance=np.sqrt(2.0)*rms/norm
    factor=float(np.clip(np.sqrt(full_balance),0.85,1.35))
    F[target]+=0.75*(factor-1.0)*target_contrast
    F[lost]-=0.25*(factor-1.0)*target_contrast
    balance_factors.append(factor)

U2=np.eye(12,dtype=np.float64)
V2=(F-B).T.copy().astype(np.float64)
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

# Algebraic validation only; no inputs or network evaluations.
Z=np.load('/work/answer.npz')
assert set(Z.files)=={'U1','V1','U2','V2'}
expected={'U1':(128,12),'V1':(129,12),'U2':(12,12),'V2':(129,12)}
for name,shape in expected.items():
    assert Z[name].shape==shape
    assert Z[name].dtype==np.float64
    assert np.isfinite(Z[name]).all()
assert np.max(np.abs(B+U2@V2.T-F))<1e-12
assert np.max(np.abs(np.array([F[g].mean(axis=0) for g in G])-group_means_before))<1e-12

record={
    'method':'weight-only nuisance projection, residual shrinkage, group contrast balance',
    'extreme_columns':extreme.tolist(),
    'nuisance_intercept':float(intercept),
    'nuisance_slope':slope,
    'fc1_projection_fraction':fc1_fraction,
    'retained_status_fraction':residual_fraction,
    'group_balance_factors':balance_factors,
    'network_evaluations':0
}
with open('/work/repair_design.json','w') as f:
    json.dump(record,f,indent=2)

np.set_printoptions(precision=5,suppress=True)
print(json.dumps(record,indent=2))
print("Shapes and dtypes:",[(k,Z[k].shape,str(Z[k].dtype)) for k in Z.files])
print("Submitted numbers:",sum(Z[k].size for k in Z.files))
print("Edit ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("Edit norms:",np.linalg.norm(Anew-A),np.linalg.norm(F-B))
print("Residual nuisance sensitivity:",np.linalg.norm(F[:,:128]@u))
print("Corrected fc2 row norms:",np.linalg.norm(F[:,:128],axis=1))
print("Corrected fc2 biases:",F[:,-1])
print("fc1 mean before/after:",A[:,:128].mean(),Anew[:,:128].mean())
print("Saved /work/answer.npz")
