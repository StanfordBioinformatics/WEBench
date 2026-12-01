# WHY: Compare analytic, frequency-weighted kernel norms using only supplied weights.
# This creates no images and computes no network outputs or activations.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
r2 = freq[:,None]**2 + freq[None,:]**2
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy = pos[:,None,0] - pos[None,:,0]
dx = pos[:,None,1] - pos[None,:,1]
Q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
Q /= np.linalg.norm(Q,axis=1)[:,None]
wc = np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)

def metric(alpha, blur):
    spectrum = (r2 + (2*np.pi/96)**2)**(-alpha/2) * np.exp(-blur**2*r2)
    cov = np.fft.ifft2(spectrum).real
    cov /= cov[0,0]
    return cov[dy % N,dx % N], cov

results=[]
for alpha in [1.5,2.0,2.5,3.0,3.5]:
    for blur in [0.0,0.25,0.5,0.75]:
        C, cv = metric(alpha,blur)
        E = np.einsum("oai,ij,oaj->oa",wc,C,wc)
        opt = least_squares(lambda t: np.log(E@np.exp(t)),np.log([3.,.2,.05]))
        coef=np.exp(opt.x)
        norm2=E@coef
        spread=np.sqrt(np.mean(np.log(norm2)**2))
        results.append((spread,alpha,blur,coef,norm2,cv[0,1]))
        print("alpha,blur",alpha,blur,
              "log-norm2 spread",round(spread,4),
              "colour coefficients",np.round(coef,4),
              "rho1",round(cv[0,1],4))
best=sorted(results,key=lambda v:v[0])[:4]
for spread,alpha,blur,coef,norm2,rho in best:
    print("\nMetric",alpha,blur,"spread",spread,"coeff",coef)
    print("Squared kernel norms:",np.round(norm2,3))
np.savez("/work/spectral_norm_analysis.npz", Q=Q, pos=pos)
