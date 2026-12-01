# WHY: Finalize the same analytic repair using the shift-invariant dispersion estimate instead of the circular mean-dependent proxy.
import numpy as np
from scipy.special import expit

F=np.asarray(W['fc1_w'],dtype=np.float64)
fb=np.asarray(W['fc1_b'],dtype=np.float64)
C=np.asarray(W['fc2_w'],dtype=np.float64)
cb=np.asarray(W['fc2_b'],dtype=np.float64)
un=np.array([0,1,4,7])
src=np.array([2,5,8,9,10,11])
dst=np.array([3,6,3,6,3,6])
tar=np.array([3,6])
r=F.mean(1)
q=F.std(1)

activity=expit((q-.054)/.004)
activity/=activity.mean()
reference=C[un].mean()
ds=reference-C[src].mean()
dt=C[tar].mean()-reference
Cnew=C.copy()
Cnew[src]+=ds*activity
Cnew[tar]-=dt*activity
cbnew=cb.copy()
cbnew[src]+=ds*activity.max()
cbnew[tar]-=dt*activity.max()

dc=Cnew[3]-Cnew[[2,8,10]].mean(0)
dd=Cnew[6]-Cnew[[5,9,11]].mean(0)
X=np.c_[np.ones(128),q-q.mean(),activity*dc,activity*dd]
coef=np.linalg.lstsq(X,r,rcond=None)[0]
resid=r-X@coef
se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(resid,resid)/(128-X.shape[1]))
beta=np.maximum(coef[-2:],0)
beta*=np.maximum(0,1-(se[-2:]/np.maximum(beta,1e-12))**2)
c=np.where(dst==3,beta[0],beta[1])/3

left=activity[:,None]*(Cnew[src]-Cnew[dst]).T
signature=((Cnew-Cnew.mean(0))@(F-r[:,None]))[src]
signature/=np.sqrt(np.mean(signature**2,axis=1,keepdims=True))
shape=np.clip(1+.5*signature,0,3)
shape/=shape.mean(1,keepdims=True)

Q=np.linalg.qr(C[un].T,mode='reduced')[0]
protected_left=left-Q@(Q.T@left)

U1=np.c_[left,protected_left].astype(np.float64)
V1=np.zeros((12,129),dtype=np.float64)
V1[:6,:128]=c[:,None]
V1[:6,128]=c
V1[6:,:128]=c[:,None]*(shape-1)
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Cnew-C,cbnew-cb].astype(np.float64)
ans=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in ans.items():
    assert np.isfinite(v).all() and v.dtype==np.float64 and np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**ans)

delta1=U1@V1
print('Final group drift coefficients:',beta)
print('Final output shifts:',ds,dt,'bias scale:',activity.max())
print('First-layer edit norm:',np.linalg.norm(delta1),'versus original:',np.linalg.norm(np.c_[F,fb]))
print('Largest first-layer entry change:',np.max(np.abs(delta1)))
print('Unaffected output-row changes:',np.max(np.abs(V2[un])))
print('Selective linear-readout preservation residual:',np.linalg.norm(C[un]@protected_left))
print('Shapes:',{k:v.shape for k,v in ans.items()})
print('Saved final /work/answer.npz; no network evaluations or accuracy tests performed.')
