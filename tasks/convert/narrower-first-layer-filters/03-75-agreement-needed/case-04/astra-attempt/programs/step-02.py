# WHY: Compute kernel-only spectral energies and downstream weight norms; no images or activations are evaluated.
import numpy as np
from scipy.optimize import minimize

W = np.load("/work/source_weights.npz")
w = W["conv1_w"]
N = 256
f = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(f,f,indexing="ij")
r2 = fx*fx+fy*fy+(2*np.pi/64)**2
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = coords[:,None,0]-coords[None,:,0]
dx = coords[:,None,1]-coords[None,:,1]

def spatial(alpha):
    spec = r2**(-alpha/2)
    cov = np.fft.ifft2(spec).real
    cov /= cov[0,0]
    return cov[dy%N,dx%N]

def energies(alpha, rho):
    S = spatial(alpha)
    R = (1-rho)*np.eye(3)+rho*np.ones((3,3))
    flat = w.reshape(32,3,15)
    return np.einsum("oci,cd,ij,odj->o",flat,R,S,flat)

for alpha in (1.6,2.0,2.2,2.4,2.8,3.2):
    print("alpha",alpha, "log-energy SD at rho .7,.8,.9,.95:",
          [round(float(np.std(np.log(energies(alpha,rho)))),4) for rho in (.7,.8,.9,.95)])
v = energies(2.2,.9)
print("energies, alpha 2.2 / rho .9:", np.round(v,4))
outnorm = np.sqrt(np.sum(W["conv2_w"]**2,axis=(0,2,3)))
print("conv2 input-channel norms:", np.round(outnorm,4))
print("energy versus conv2 squared-norm log correlation:",
      np.corrcoef(np.log(v),np.log(outnorm**2))[0,1])
print("spatial covariance, alpha 2.2:\n",np.round(spatial(2.2)[7].reshape(3,5),4))

# A diagnostic of the near-equal first-layer BN-scale hypothesis, not a behavior fit.
def objective(p):
    return np.var(np.log(energies(float(p[0]),float(p[1]))))
res = minimize(objective,[2.2,.9],bounds=[(1.0,3.5),(.3,.995)],method="Nelder-Mead")
print("weight-energy equalization diagnostic:",res.x, res.fun)
print("diagnostic energies:",np.round(energies(*res.x),4))
