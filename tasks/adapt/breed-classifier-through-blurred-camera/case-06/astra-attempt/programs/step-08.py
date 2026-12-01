# WHY: Estimate a low-dimensional analytic image-spectrum prior from folded-weight energy balance.
# The objective is a statistic of the supplied weights, not examples, activations, or predictions.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
K=np.einsum("rc,ochw->orhw",Q,z["conv1_w"]).reshape(32,3,15)
coords=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
d=coords[:,None,:]-coords[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
cache={}
def channel_energies(alpha):
    key=round(float(alpha),9)
    if key not in cache:
        P=(r2+(2*np.pi/96)**2)**(-alpha/2)*np.exp(-.20*r2)
        C=np.fft.ifft2(P).real
        C/=C[0,0]
        G=C[d[:,:,0]%N,d[:,:,1]%N]
        cache[key]=np.einsum("bci,ij,bcj->bc",K,G,K)
    return cache[key]
def objective(t):
    alpha,rho=t
    e=(1+2*rho)*channel_energies(alpha)[:,0]
    e+=(1-rho)*channel_energies(alpha+.5)[:,1:].sum(1)
    return np.var(np.log(e))
res=minimize(objective,[2.9,.95],method="Nelder-Mead",
             bounds=[(1.8,3.6),(.75,.995)],
             options={"xatol":1e-6,"fatol":1e-10,"maxiter":200})
alpha,rho=res.x
e=(1+2*rho)*channel_energies(alpha)[:,0]+(1-rho)*channel_energies(alpha+.5)[:,1:].sum(1)
print("Estimated luminance exponent and RGB correlation:",res.x)
print("Log-energy spread:",np.sqrt(res.fun))
print("Relative filter energies:",np.round(e/np.exp(np.mean(np.log(e))),3))
print("Optimizer converged:",res.success)
np.savez("/work/prior_parameters.npz",alpha=alpha,rho=rho,Q=Q,
         soft_cutoff=2*np.pi/96,optical_smoothing=.20)
