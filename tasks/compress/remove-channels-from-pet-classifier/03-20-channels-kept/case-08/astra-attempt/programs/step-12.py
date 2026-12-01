# WHY: Solve a covariance-matrix completion problem using convolution weights and BN constants only.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
O=np.load("/work/objective_weights.npz")
F=np.load("/work/field_metric.npz")
S=np.load("/work/metric_conv5_gram.npz")["S"]
E=O["E"]; rho=float(F["rho"]); off=F["offset"]
target=1-np.mean(off**2,axis=0)
positions=np.arange(7)-3
pair=np.zeros((7,7))
for k in range(7):
    for l in range(7):
        pair[k,l]=sum(0<=r+positions[k]<8 and 0<=r+positions[l]<8 for r in range(8))/8
pair*=rho**np.abs(positions[:,None]-positions[None,:])
K=np.einsum("ick,kl,idl->icd",E,pair,E,optimize=True)
L=np.linalg.cholesky(S)
Q0=(L.T@K)@L/target[:,None,None]
Q1=np.einsum("ia,ib->iab",L,L)/np.diag(S)[:,None,None]
Q=np.concatenate([Q0,Q1])
flat=Q.reshape(256,-1)
reg=.01
calls=[0]
def fun(lam):
    P=np.eye(128)+np.tensordot(lam,Q,axes=1)
    try:
        ch=cho_factor(P,lower=True,check_finite=False)
    except np.linalg.LinAlgError:
        return 1e40,np.zeros_like(lam)
    V=cho_solve(ch,np.eye(128),check_finite=False)
    value=-2*np.log(np.diag(ch[0])).sum()+lam.sum()+reg/2*(lam@lam)
    grad=1-flat@V.ravel()+reg*lam
    calls[0]+=1
    return value,grad
res=minimize(fun,np.zeros(256),jac=True,method="L-BFGS-B",
             options={"maxiter":1000,"maxcor":30,"ftol":1e-13,"gtol":1e-8,"maxls":50})
P=np.eye(128)+np.tensordot(res.x,Q,axes=1)
V=np.linalg.inv(P)
Snew=L@V@L.T
oldvar=np.einsum("icd,cd->i",K,S)
newvar=np.einsum("icd,cd->i",K,Snew)
print("completion",res.message,"iterations",res.nit,"calls",calls[0])
print("relative variance RMS prior/corrected",
      np.sqrt(np.mean((oldvar/target-1)**2)),np.sqrt(np.mean((newvar/target-1)**2)))
print("relative diagonal changes",np.quantile(np.diag(Snew)/np.diag(S),[0,.1,.5,.9,1]))
print("relative covariance eigenvalues",np.quantile(np.linalg.eigvalsh(V),[0,.1,.5,.9,1]))
print("KL correction",np.trace(V)-np.linalg.slogdet(V)[1]-128)
# Build an alternative pooled filter metric, still using only weight contractions.
Em=np.zeros((8,128,8,128))
for r in range(8):
    for k in range(7):
        u=r+k-3
        if 0<=u<8: Em[r,:,u,:]=E[:,:,k]
dist=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
G=np.einsum("ricd,ch,de,sjhe->rsij",Em,rho**dist,Snew,Em,optimize=True)
raw=np.einsum("rrii->i",G)/8
scale=np.sqrt(target/raw)
G*=scale[None,None,:,None]*scale[None,None,None,:]
Li=F["Li"]
np.savez("/work/completed_metric.npz",S=Snew,G=G,P=G@Li.T,J=Li@G@Li.T,
         Q=np.einsum("rrij->ij",G)/8+off.T@off/8)
