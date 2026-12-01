# WHY: Refine a weight-derived covariance metric using stored BN variances and inspect downstream-weighted tensor norms.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import minimize_scalar
D=np.load("/work/source_weights.npz")
G=np.load("/work/geometry.npz")
Q=D["conv6_w"]/np.sqrt(D["bn6_var"][:,None,None,None]+1e-5)
Q=Q.reshape(128,128,7)
S=G["S5"]; m=G["m5"]
off=np.arange(-3,4)
mask=((np.arange(8)[:,None]+off[None,:]>=0)&(np.arange(8)[:,None]+off[None,:]<8)).astype(float)
overlap=mask.T@mask/8
# This is a weight-derived mean direction, not evaluation on an image.
edge=np.einsum("ict,c,rt->ir",Q,m,mask,optimize=True)
edge-=edge.mean(1,keepdims=True)
edgecov=edge@edge.T/8
def cov(rho,padding=True):
    R=rho**np.abs(off[:,None]-off[None,:])
    if padding: R=R*overlap
    return np.einsum("ict,cd,tu,jdu->ij",Q,S,R,Q,optimize=True)+(edgecov if padding else 0)
def score(rho):
    diag=np.diag(cov(rho))
    return np.mean(np.log(diag)**2)
res=minimize_scalar(score,bounds=(0,.9),method="bounded")
rho=float(res.x)
C0=cov(rho)
sd=np.sqrt(np.diag(C0))
C=C0/sd[:,None]/sd[None,:]
print("BN-variance-derived spatial coefficient",rho,"log variance error",res.fun)
print("unscaled variance quantiles",np.quantile(sd**2,[0,.1,.5,.9,1]))
print("edge component trace fraction",np.trace(edgecov)/np.trace(C0))
t=D["bn6_beta"]/D["bn6_gamma"]
F=D["fc1_w"]*D["bn6_gamma"][None,:]
B=D["fc2_w"]-D["fc2_w"].mean(0)
def hc(t,n):
    if n==0: return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    if n==1: return ndtr(t)
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)*eval_hermitenorm(n-2,-t)*np.exp(-.5*gammaln(n+1))
for name,H in [("fc1",np.eye(128)),("fc2-projected",B.T@B),("combined",np.eye(128)+B.T@B)]:
    J=F.T@H@F
    energies=[np.sum(J*np.outer(hc(t,n),hc(t,n))*C**n) for n in range(1,21)]
    print(name,"energies",np.round(energies[:8],3),"linear fraction",energies[0]/sum(energies))
np.savez("/work/metric.npz",C=C,rho=rho,C0=C0,S=S,m=m,edge=edge,sd=sd)
