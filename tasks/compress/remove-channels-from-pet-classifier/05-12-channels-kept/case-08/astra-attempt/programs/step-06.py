# WHY: Infer a regularized spatial weight metric solely from convolution weights and stored BN variances.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load('/work/inspection.npz')
A=D['A'].reshape(128,128,7)
S=np.load('/work/metrics.npz')['S5']
offset=np.arange(-3,4)
occupancy=(8-np.maximum(0,np.maximum(offset[:,None],offset[None,:]))
             +np.minimum(0,np.minimum(offset[:,None],offset[None,:])))/8
# Quadratic forms indexed by pairs of vertical kernel taps.
J=np.einsum('ick,cd,idl->ikl',A,S,A,optimize=True)
target=np.asarray(W['bn6_gamma'])**2
lag=np.abs(offset[:,None]-offset[None,:])
def evaluate(r):
    spatial=occupancy*r**lag
    pred=np.einsum('ikl,kl->i',J,spatial)
    # Relative-error scalar normalization of two stored-weight quadratic forms.
    z=pred/target
    scale=np.sum(z)/np.sum(z*z)
    loss=np.mean((scale*z-1)**2)
    return loss,scale,pred
res=minimize_scalar(lambda r:evaluate(r)[0],bounds=(0,.98),method='bounded')
for r in [0,.25,.5,.75,.9,float(res.x)]:
    loss,scale,pred=evaluate(r)
    print("rho",round(r,5),"scale",round(scale,4),"relative quadratic-form RMSE",round(np.sqrt(loss),4),
          "ratios",np.round(np.quantile(scale*pred/target,[0,.1,.5,.9,1]),3))
rho=float(res.x)
spatial=occupancy*rho**lag
C=np.einsum('ick,cd,jdl,kl->ij',A,S,A,spatial,optimize=True)
R=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
F=D['F']; RF=F.T@F
RF/=np.sqrt(np.outer(np.diag(RF),np.diag(RF)))
mask=~np.eye(128,dtype=bool)
print("spatial metric correlation with fc1 Gram",np.corrcoef(R[mask],RF[mask])[0,1])
ev,Q=np.linalg.eigh(R)
X=Q*np.sqrt(np.maximum(ev,1e-12))
s=np.linalg.svd((F*W['bn6_gamma'])@X,compute_uv=False)
print("matrix top12 energy",sum(s[:12]**2)/sum(s**2))
print("correlation extrema",np.min(R),np.quantile(np.max(R-np.eye(128),axis=1),[0,.5,1]))
np.savez('/work/spatial_metric.npz',R=R,rho=rho,spatial=spatial)
