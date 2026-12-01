# WHY: Infer a stationary covariance model from folded first-layer weight normalization only.
# No images, network outputs, or hidden activations are computed.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
dc=w.sum((2,3))
X=np.column_stack([np.ones(32),dc])
coef=np.linalg.lstsq(X,z["conv1_b"],rcond=None)[0]
mu=-coef[1:]
coords=np.array([(i,j) for i in range(3) for j in range(5)])
r=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
wf=w.reshape(32,3,15)
def unpack(t):
    L=np.array([[np.exp(t[0]),0,0],[t[1],np.exp(t[2]),0],
                [t[3],t[4],np.exp(t[5])]])
    C=L@L.T
    ell=np.exp(t[6]); power=np.exp(t[7])
    return C,ell,power
def variances(t):
    C,ell,p=unpack(t)
    R=np.exp(-(r/ell)**p)
    return np.einsum("icp,cd,pq,idq->i",wf,C,R,wf,optimize=True)
C0=np.array([[1.0,.9,.8],[.9,1.0,.9],[.8,.9,1.1]])
L=np.linalg.cholesky(C0)
t0=[np.log(L[0,0]),L[1,0],np.log(L[1,1]),L[2,0],L[2,1],np.log(L[2,2]),np.log(8),np.log(.9)]
def objective(t):
    C,ell,p=unpack(t)
    # Weak parameter regularization avoids making the BN-normalization assumption exact.
    prior=np.array([np.log(ell/8)/4,np.log(p/.9)/4])
    return np.r_[np.log(variances(t)),prior]
lo=[-3,-3,-3,-3,-3,-3,np.log(.5),np.log(.35)]
hi=[1,3,1,3,3,1,np.log(100),np.log(1.8)]
fit=least_squares(objective,t0,bounds=(lo,hi),max_nfev=1500)
C,ell,p=unpack(fit.x)
v=variances(fit.x)
print("Mean standardized RGB inferred from biases:",mu)
print("Pixel RGB covariance:\n",C)
print("spatial ell and power:",ell,p)
print("output weight-quadratic variances:",np.round(v,3))
print("RMS log-variance residual:",np.sqrt(np.mean(np.log(v)**2)))
np.savez("/work/statistical_prior.npz",mu=mu,C=C,ell=ell,power=p,
         bn_intercept=coef[0],variance=v)
