# WHY: Refine Gaussian-erf uncertainty propagation using bias-aware covariance integrals
# of weight Gram matrices; these are distributional equations, not network evaluations.
import numpy as np
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/sensor_posterior_moments.npz")
W1=D["W1"]; W2=D["W2"]; R=M["residual_cov"]
S=W1@W1.T
V=W1@R@W1.T
denv=np.diag(S)+2/np.pi
den=np.sqrt(np.outer(denv,denv))
r1=S/den
r0=(S-V)/den
a=D["b1"]/np.sqrt(denv)
u,weights=leggauss(64)
mid=(r1+r0)/2
half=(r1-r0)/2
Hres=np.zeros_like(S)
for t,w in zip(u,weights):
    rho=mid+half*t
    d=1-rho*rho
    expo=-(a[:,None]**2-2*rho*np.outer(a,a)+a[None,:]**2)/(2*d)
    Hres+=w*np.exp(expo)/(2*np.pi*np.sqrt(d))
Hres=4*half*Hres
Hres=(Hres+Hres.T)/2
ev,U=np.linalg.eigh(Hres)
print("Bias-aware residual-covariance smallest eigenvalue",ev[0])
Hres=(U*np.maximum(ev,0))@U.T
scale1=1/np.sqrt(1+(np.pi/2)*np.maximum(np.diag(V),0))
var2=np.einsum("ij,jk,ik->i",W2,Hres,W2)
scale2=1/np.sqrt(1+(np.pi/2)*np.maximum(var2,0))
answer={
    "mu": M["center"].copy(),
    "P": D["P"]@M["B"],
    "W1": scale1[:,None]*W1,
    "b1": scale1*D["b1"],
    "W2": scale2[:,None]*W2,
    "b2": scale2*D["b2"],
    "W3": D["W3"].copy(),
    "b3": D["b3"].copy(),
}
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
for v in answer.values():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/uncertainty_design.npz",scale1=scale1,scale2=scale2,
         hidden_residual_cov=Hres,first_preactivation_residual_cov=V)
print("Refined second-layer softening min/median/max",
      scale2.min(),np.median(scale2),scale2.max())
print("Final file keys",list(np.load("/work/answer.npz").keys()))
print("No accuracy tests or EXECUTE passes have been run.")
