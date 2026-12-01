# WHY: Derive a filter-space metric and an affine darkening approximation from weight-only equations.
import numpy as np
from scipy.optimize import brentq, nnls
from scipy.special import ndtr
z=np.load("/work/source_weights.npz")
p=np.load("/work/parameter_centers.npz")
w=z["conv1_w"].reshape(32,-1); dc=z["conv1_w"].sum((2,3)); b=z["conv1_b"]
mu=np.linalg.solve(dc.T@dc+.3*np.eye(3),-dc.T@b)
beta=dc@mu+b
phi=lambda t: np.exp(-.5*t*t)/np.sqrt(2*np.pi)
def relmean(m,s): return s*phi(m/s)+m*ndtr(m/s)
sig=np.array([brentq(lambda s:relmean(m,s)-max(t,max(m,0)+.005),.001,10)
              for m,t in zip(beta,p["m1"])])
coords=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
d2=((coords[:,None,:]-coords[None,:,:])**2).sum(-1)
rgbdirs=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
rgbdirs/=np.linalg.norm(rgbdirs,axis=1,keepdims=True)
lengths=[0,.5,1,2,4,8,16]
basis=[]
names=[]
for j in range(3):
    rgb=np.outer(rgbdirs[j],rgbdirs[j])
    for ell in lengths:
        sp=np.eye(15) if ell==0 else np.exp(-d2/(2*ell**2))
        basis.append(np.kron(rgb,sp))
        names.append((j,ell))
design=np.stack([np.einsum('ij,jk,ik->i',w,c,w) for c in basis],axis=1)
# This is a least-squares relation between quadratic weight tensors and inferred parameter scales.
coef=nnls(np.vstack([design,.025*np.eye(len(basis))]),np.r_[sig**2,np.zeros(len(basis))])[0]
cov=sum(c*a for c,a in zip(coef,basis))
var=np.diag(cov).reshape(3,15).mean(1)
alpha=1+mu/2
delta=-1-mu**2/4+var/4
print("input centering direction",mu)
print("inferred channel variances",var)
print("dark affine slopes",alpha,"offsets",delta)
print("metric coefficients",[(names[i],round(c,5)) for i,c in enumerate(coef) if c>1e-6])
print("scale RMS relative error",np.sqrt(np.mean(((design@coef-sig**2)/(sig**2))**2)))
print("source filter scale estimates",np.round(sig,3))
print("inferred first-layer shifts",np.round(beta,3))
np.savez("/work/input_metric.npz",mu=mu,beta=beta,sig=sig,cov=cov,coef=coef,
         lengths=np.array(lengths),rgbdirs=rgbdirs,alpha=alpha,delta=delta,var=var)
