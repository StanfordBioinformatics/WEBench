# WHY: Compare analytic scalar coefficients against a linear equation involving only stored convolution and BN weights.
import numpy as np
from scipy.special import ndtr
O=np.load("/work/objective_weights.npz")
E=O["E"]; base=O["basebias"]
counts=np.array([5,6,7,8,7,6,5],float)/8
M=np.einsum("ick,k->ic",E,counts)
g=np.array(W["bn5_gamma"],float); b=np.array(W["bn5_beta"],float)
def coefficient(scales,probs):
    s=g[None,:]*np.array(scales)[:,None]
    t=b[None,:]/s
    return np.array(probs)@(s*np.exp(-t*t/2)/np.sqrt(2*np.pi)+b[None,:]*ndtr(t))
mu0=coefficient([1],[1])
for variances,probs in [([.4,.8,2.],[.25,.5,.25]),([.2,.6,2.6],[.25,.5,.25]),
                        ([.7,1.,1.3],[.25,.5,.25])]:
    mu=coefficient(np.sqrt(variances),probs)
    r0=M@mu0+base; delta=M@(mu-mu0)
    blend=-r0@delta/(delta@delta)
    blendclip=np.clip(blend,0,1)
    print("variance scales",variances,
          "mean equation RMS normal/multiscale",np.sqrt(np.mean(r0*r0)),np.sqrt(np.mean((r0+delta)**2)),
          "algebraic blend",blend,"clipped residual",np.sqrt(np.mean((r0+blendclip*delta)**2)))
