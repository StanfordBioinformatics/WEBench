# WHY: Construct a BN-calibrated weight metric and inspect symmetric weight-product energies.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, eval_hermitenorm, factorial
V=np.load("/work/weights.npz"); Z=np.load("/work/folded.npz"); M=np.load("/work/metric_parts.npz")
A=Z["A"]; F=Z["F"]; Ac=A.reshape(128,128,7)
g=V["bn6_gamma"].astype(float); t=V["bn6_beta"].astype(float)/g
off=np.arange(-3,4)
def covariance(rho):
    T=M["valid"]*rho**np.abs(off[:,None]-off[None,:])
    return np.einsum("icr,cd,rs,jds->ij",Ac,M["C5"],T,Ac,optimize=True)+M["padcov"]
def criterion(rho):
    return np.mean(np.log(np.diag(covariance(rho))/(g*g))**2)
res=minimize_scalar(criterion,bounds=(0.0,0.95),method="bounded")
C=covariance(res.x)
R=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
ev,Q=np.linalg.eigh(R); ix=np.argsort(ev)[::-1]; ev=ev[ix]; Q=Q[:,ix]
D=Q*np.sqrt(np.maximum(ev,1e-10))
Dinv=(Q/np.sqrt(np.maximum(ev,1e-10))).T
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coeff=np.stack([g*(phi+t*ndtr(t)),g*ndtr(t)]+
               [g*phi*eval_hermitenorm(n-2,-t)/factorial(n) for n in range(2,17)])
energies=[]
for n in range(1,17):
    Fn=F*coeff[n][None,:]
    energy=factorial(n)*np.sum((Fn.T@Fn)*(R**n))
    energies.append(energy)
print("chosen rho from BN tensors",res.x,"criterion",res.fun)
print("metric eigenvalues",np.round(ev,5))
print("symmetric-product energies orders 1..16",np.round(energies,5))
sv=np.linalg.svd((F*coeff[1][None,:])@D,compute_uv=False)
print("linear product singular values",np.round(sv[:30],4))
print("linear product top10/top20 fraction",np.sum(sv[:10]**2)/np.sum(sv**2),np.sum(sv[:20]**2)/np.sum(sv**2))
print("source constant term norm",np.linalg.norm(F@coeff[0]+V["fc1_b"]))
np.savez("/work/metric.npz",R=R,D=D,Dinv=Dinv,coeff=coeff,rho=res.x,energies=energies)
