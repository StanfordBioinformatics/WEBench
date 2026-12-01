# WHY: Refine a parametric kernel metric using only the source weight tensors.
# The objective balances weighted row norms; it uses no examples, labels,
# network outputs, or activations.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_arrays.npz")
K=z["conv1_w"].reshape(32,3,15)
coords=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
centers=np.array([(i,j) for i in range(0,64,2) for j in range(0,64,2)])
loc=centers[:,None,:]+coords[None,:,:]
valid=np.all((loc>=0)&(loc<64),axis=2).astype(float)
coverage_pairs=valid.T@valid/len(valid)
n=256
f=np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy+(1/128)**2
def energies(params):
    alpha,rho=params
    P=r2**(-alpha); P/=P.mean()
    r=np.fft.ifft2(P).real
    R=r[delta[:,:,0]%n,delta[:,:,1]%n]*coverage_pairs
    C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    return np.einsum("oci,cd,ij,odj->o",K,C,R,K)
def objective(params):
    q=np.log(energies(params))
    return np.mean((q-q.mean())**2)
res=minimize(objective,[1.3,.95],bounds=[(1.,1.8),(.7,.995)],
             method="L-BFGS-B",options={"ftol":1e-13,"gtol":1e-8})
print("Weight-only norm-balance optimum:",res.x)
print("Optimization success:",res.success)
for p in ([1.2,.9],[1.3,.95],[1.4,.96],res.x):
    e=energies(p)
    print("metric",np.asarray(p),"log-energy dispersion",objective(p),
          "kernel norms",np.round(np.sqrt(e),3))
np.savez("/work/metric_refinement.npz",alpha=res.x[0],rho=res.x[1],
         energy=energies(res.x),objective=res.fun)
