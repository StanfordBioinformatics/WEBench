# WHY: Construct the submission from an explicit weight-only inverse-drift design; no network is run or fitted to behavior.
import numpy as np
from scipy.special import expit

F=np.asarray(W['fc1_w'],dtype=np.float64)
fb=np.asarray(W['fc1_b'],dtype=np.float64)
C=np.asarray(W['fc2_w'],dtype=np.float64)
cb=np.asarray(W['fc2_b'],dtype=np.float64)
un=np.array([0,1,4,7])
src=np.array([2,5,8,9,10,11])
dst=np.array([3,6,3,6,3,6])
targets=np.array([3,6])

# A conservative proxy for whether a hidden unit's weights have been substantially trained.
r=F.mean(axis=1)
q=F.std(axis=1)
activity=expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007))
activity/=activity.mean()

# Exchangeable healthy-class weight-mean prior, referenced to the unchanged-label rows.
reference=C[un].mean()
source_shift=reference-C[src].mean()
target_shift=C[targets].mean()-reference
Cnew=C.copy()
Cnew[src]+=source_shift*activity[None,:]
Cnew[targets]-=target_shift*activity[None,:]
# A bias has no hidden-unit inactivity; use the full-activity end of the same correction.
bias_activity=activity.max()
cbnew=cb.copy()
cbnew[src]+=source_shift*bias_activity
cbnew[targets]-=target_shift*bias_activity

# Infer the shared first-layer drift from weight means, controlling for weight dispersion.
dc=Cnew[3]-Cnew[[2,8,10]].mean(axis=0)
dd=Cnew[6]-Cnew[[5,9,11]].mean(axis=0)
X=np.c_[np.ones(128),activity-activity.mean(),q-q.mean(),activity*dc,activity*dd]
coef=np.linalg.lstsq(X,r,rcond=None)[0]
resid=r-X@coef
se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(resid,resid)/(128-X.shape[1]))
beta=np.maximum(coef[-2:],0)
beta*=np.maximum(0,1-(se[-2:]/np.maximum(beta,1e-12))**2)
per_source=np.where(dst==3,beta[0],beta[1])/3

# Inverse relabelling directions in hidden-weight space.
left=activity[:,None]*(Cnew[src]-Cnew[dst]).T

# A modest feature-selective component derived solely from cross-layer weight products.
# These are weight factors, not input examples or computed activations.
Fcenter=F-r[:,None]
Ccenter=Cnew-Cnew.mean(axis=0,keepdims=True)
signature=(Ccenter@Fcenter)[src]
signature/=np.sqrt(np.mean(signature**2,axis=1,keepdims=True))
shape=np.clip(1+.5*signature,0,3)
shape/=shape.mean(axis=1,keepdims=True)
selective=per_source[:,None]*(shape-1)

# Protect unaffected linear readouts from the feature-selective part.
Q=np.linalg.qr(C[un].T,mode='reduced')[0]
left_selective=left-Q@(Q.T@left)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=left
U1[:,6:]=left_selective
V1[:6,:128]=per_source[:,None]
V1[:6,128]=per_source
V1[6:,:128]=selective

U2=np.eye(12,dtype=np.float64)
V2=np.c_[Cnew-C,cbnew-cb].astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
np.savez('/work/answer.npz',**answer)

delta=U1@V1
print('OUTPUT SHIFTS: source, target, bias activity',source_shift,target_shift,bias_activity)
print('FIRST-LAYER DRIFT: coefficients, SE, shrunk coefficients',coef[-2:],se[-2:],beta)
print('First-layer common/selective/total edit norms',
      np.linalg.norm(left@V1[:6]),np.linalg.norm(left_selective@V1[6:]),np.linalg.norm(delta))
print('First-layer original norm',np.linalg.norm(np.c_[F,fb]))
print('Selective unaffected-readout product norm',np.linalg.norm(C[un]@left_selective))
print('Unaffected output weight and bias changes',np.max(np.abs(V2[un])))
print('Edit ranks',np.linalg.matrix_rank(delta),np.linalg.matrix_rank(V2))
print('Largest submitted magnitude',max(np.max(np.abs(x)) for x in answer.values()))
print('Saved /work/answer.npz')
