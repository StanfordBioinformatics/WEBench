# WHY: Refine a weight-only spectral metric, accounting analytically for the source geometry.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
A = np.load("/work/spectral_norm_analysis.npz")
Q, pos = A["Q"], A["pos"]
wc = np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
N=256
freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+pos[None,:,:]>=0)&
             (centres[:,None,:]+pos[None,:,:]<64),axis=2).astype(float)
mask=valid.T@valid/len(valid)

def spatial(alpha,blur,kappa,padded):
    spectrum=(r2+kappa*kappa)**(-alpha/2)*np.exp(-blur*blur*r2)
    cv=np.fft.ifft2(spectrum).real
    cv/=cv[0,0]
    C=cv[dy%N,dx%N]
    if padded:
        C=C*mask
    return C,cv

all_results=[]
for padded in [False,True]:
    for kappa in [0.04,0.06545,0.1,0.16,0.25]:
        def residual(p):
            C,_=spatial(p[0],p[1],kappa,padded)
            E=np.einsum("oai,ij,oaj->oa",wc,C,wc)
            return np.log(E@np.exp(p[2:]))
        opt=least_squares(residual,[3.,.4,np.log(3.5),np.log(.17),np.log(.037)],
                          bounds=([1.,0.,-6,-6,-8],[5.,1.5,4,2,2]),
                          xtol=1e-9,ftol=1e-9,gtol=1e-8)
        C,cv=spatial(opt.x[0],opt.x[1],kappa,padded)
        score=np.sqrt(np.mean(opt.fun**2))
        result=(score,padded,kappa,opt.x.copy(),np.exp(opt.fun),cv[0,1])
        all_results.append(result)
        print("padded",padded,"kappa",kappa,
              "alpha/blur",np.round(opt.x[:2],4),
              "color coeffs",np.round(np.exp(opt.x[2:]),4),
              "log-norm2 spread",round(score,5),"rho1",round(cv[0,1],5))
for score,padded,kappa,p,norms,rho in sorted(all_results,key=lambda x:x[0])[:3]:
    print("\nBest:",padded,kappa,np.round(p[:2],4),np.round(np.exp(p[2:]),4))
    print("Squared kernel norms:",np.round(norms,3))
np.savez("/work/padding_geometry.npz", mask=mask, valid_fraction=valid.mean(axis=0),
         pos=pos,Q=Q)
