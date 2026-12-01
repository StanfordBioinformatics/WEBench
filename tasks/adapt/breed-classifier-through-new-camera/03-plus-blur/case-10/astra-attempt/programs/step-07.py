# WHY: Infer a structured spectral metric from folded weight norms alone; no images, outputs, or activations are used.
import numpy as np
from scipy.optimize import minimize
d=np.load("/work/source_arrays.npz")
s=np.load("/work/operator_design.npz")
K=d["conv1_w"]
N=64
om=s["omega"]
sc=np.sqrt(2.)*np.ones(N);sc[[0,-1]]=1.
def gram(offset):
    ix=2*np.arange(32)[None,:]+np.array(offset)[:,None]
    U=np.cos(ix[:,:,None]*om)*sc
    U*=((ix>=0)&(ix<64))[:,:,None]
    return np.einsum("iqk,jqk->ijk",U,U)/32
Gy,Gx=gram([-1,0,1]),gram([-2,-1,0,1,2])
# Frequency-by-frequency quadratic forms of the stored kernels.
Ri=np.einsum("ochw,ocij,hik,wjl->okl",K,K,Gy,Gx,optimize=True)
Kl=K.sum(axis=1)
Rl=np.einsum("ohw,oij,hik,wjl->okl",Kl,Kl,Gy,Gx,optimize=True)
radial=(np.pi/(2*N))**2+om[:,None]**2+om[None,:]**2
def objective(theta):
    exponent,rho=theta
    P=radial**(-exponent/2)
    energies=np.einsum("okl,kl->o",(1-rho)*Ri+rho*Rl,P)
    lognorm=.5*np.log(energies)
    r=lognorm-lognorm.mean()
    return np.mean(r*r)
res=minimize(objective,[2.4,.93],method="L-BFGS-B",
             bounds=[(1.5,3.25),(.7,.99)],
             options={"ftol":1e-13,"gtol":1e-9,"maxiter":200})
exponent,rho=res.x
print("Weight-only metric optimum:",res.x,"objective:",res.fun,"success:",res.success)
print("Initial metric objective:",objective([2.,.9]))
for nu in [2.,2.25,2.5,2.75]:
    print("exponent",nu,"norm-spread objectives at rho .9/.95/.98:",
          [round(objective([nu,r]),6) for r in [.9,.95,.98]])
P=radial**(-exponent/2)
modes=np.cos(np.arange(N)[:,None]*om)*sc
me=(modes*modes).mean(0)
P/=np.einsum("kl,k,l->",P,me,me)
energies=np.einsum("okl,kl->o",(1-rho)*Ri+rho*Rl,P)
print("Source kernel metric norms:",np.round(np.sqrt(energies),4))
np.savez("/work/refined_metric.npz",exponent=exponent,rho=rho,prior=P,
         Gy=Gy,Gx=Gx,mode_energy=me,omega=om,objective=res.fun)
