# WHY: Derive a regularized covariance metric from folded weight/bias relations, solely for weight-space compression.
import numpy as np
from scipy.optimize import lsq_linear, brentq
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
cal=dict(np.load("/work/weight_calibration.npz"))
a=w["conv1_w"]; dc=a.sum(axis=(2,3)); b=w["conv1_b"]
# Treat the small learned BN shift as a regularized residual.
rgbmean=np.linalg.solve(dc.T@dc+0.1*np.eye(3),-dc.T@(b+0.02))
beta1=b+dc@rgbmean
def relumean(beta,sigma):
    z=beta/sigma
    return sigma*np.exp(-z*z/2)/np.sqrt(2*np.pi)+beta*ndtr(z)
def infer_sigma(mu,beta):
    return np.array([brentq(lambda s:relumean(v,s)-max(u,max(v,0)+1e-5),1e-6,20)
                     for u,v in zip(mu,beta)])
sig1=infer_sigma(cal["mean1"],beta1)
print("Inferred RGB centering:",rgbmean)
print("BN1 residual shift:",np.round(beta1,3))
print("BN1 scale estimates:",np.round(sig1,3))
# PSD covariance basis: stationary Gaussian spatial kernels times RGB outer products.
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2],[1,0,0],[0,1,0],[0,0,1]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
lengths=np.array([0,0.65,1.2,2.5,5.,12.,40.])
coords=np.array([(r,c) for r in range(3) for c in range(5)])
dist=((coords[:,None]-coords[None,:])**2).sum(2)
kernels=[np.eye(15) if ell==0 else np.exp(-dist/(2*ell*ell)) for ell in lengths]
bases=np.array([np.kron(np.outer(v,v),k) for v in colors for k in kernels])
flat=a.reshape(32,-1)
Q=np.einsum("ni,kij,nj->nk",flat,bases,flat)
target=sig1**2
# A mild minimum-norm regularization stabilizes the underdetermined covariance model.
sc=np.sqrt((Q*Q).sum(0))
penalty=0.08
coef=lsq_linear(np.r_[Q,np.sqrt(penalty)*np.diag(np.maximum(sc,0.5))],
                np.r_[target,np.zeros(len(bases))],bounds=(0,np.inf),tol=1e-12).x
pred=Q@coef
print("variance-fit relative residual:",np.linalg.norm(pred-target)/np.linalg.norm(target))
print("covariance coefficients [RGB direction, length]:\n",np.round(coef.reshape(6,-1),4))
print("implied RGB covariance:\n",np.einsum("i,ij,ik->jk",coef.reshape(6,-1).sum(1),colors,colors))
cal.update(rgbmean=rgbmean,beta1=beta1,sigma1=sig1,cov_colors=colors,cov_lengths=lengths,cov_coef=coef)
for i in (2,5):
    cal[f"sigma{i}"]=infer_sigma(cal[f"mean{i}"],cal[f"beta{i}"])
    print("layer",i,"scale range",np.quantile(cal[f"sigma{i}"],[0,.25,.5,.75,1]))
np.savez("/work/weight_calibration.npz",**cal)
