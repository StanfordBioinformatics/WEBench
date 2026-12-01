# WHY: Test weight-only spectral-model sensitivity; no examples, activations, or logits are used.
import numpy as np
from scipy.optimize import minimize

z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
v = z["conv2_w"]
N = 128
freq = np.fft.fftfreq(N)*2*np.pi
fy, fx = np.meshgrid(freq, freq, indexing="ij")
r2 = fx*fx + fy*fy
F = np.fft.fft2(w, s=(N,N), axes=(-2,-1))
ind = np.sum(np.abs(F)**2, axis=1)
common = np.abs(np.sum(F,axis=1))**2
vnorm = np.sum(v*v, axis=(0,2,3))
vnorm /= np.exp(np.mean(np.log(vnorm)))

def energy(par, cutoff):
    alpha,rho,blur = par
    p = (r2+cutoff**2)**(-alpha/2)*np.exp(-blur**2*r2)
    p /= p.sum()
    return np.einsum("oyx,yx->o",(1-rho)*ind+rho*common,p)

models=[]
for cutoff in [.05,.10,.20]:
    for beta in [0,.25,.5]:
        def obj(par):
            e=energy(par,cutoff)
            return np.var(np.log(e)-beta*np.log(vnorm))
        res=minimize(obj,[3,.94,.3],bounds=[(1,4.5),(.5,.995),(0,1.2)],
                     method="L-BFGS-B")
        models.append((cutoff,beta,*res.x,np.sqrt(res.fun)))
        print("cutoff, outgoing-norm exponent, alpha, rho, blur, residual SD:",
              np.round(models[-1],4))
        p=(r2+cutoff**2)**(-res.x[0]/2)*np.exp(-res.x[2]**2*r2)
        p/=p.sum()
        c=np.fft.ifft2(p).real*N*N
        print("  correlations:",np.round(c[0,:5],4))
np.save("/work/spectral_model_diagnostics.npy",np.asarray(models))
