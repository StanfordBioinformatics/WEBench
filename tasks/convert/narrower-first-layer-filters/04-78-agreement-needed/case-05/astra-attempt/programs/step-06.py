# WHY: Check identifiability of the weight-derived spectral metric by varying its cutoff; no network execution or behavioral fitting.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dif=pos[:,None,:]-pos[None,:,:]
mask=np.array([((pos[:,0]+y>=0)&(pos[:,0]+y<64)&
                (pos[:,1]+x>=0)&(pos[:,1]+x<64))
               for y in range(0,64,2) for x in range(0,64,2)],float)
MM=mask.T@mask/len(mask)
N=256; f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy; pixel=(np.sinc(fx)*np.sinc(fy))**2
def V(alpha,cutoff,ratios,padding):
    vals=[]
    for c in range(3):
        S=(r2+cutoff**2)**(-(alpha+(0.6 if c else 0))/2)*pixel
        cov=np.fft.ifft2(S).real; cov/=cov[0,0]
        C=cov[dif[:,:,0]%N,dif[:,:,1]%N]
        if padding: C*=MM
        vals.append(np.einsum("oi,ij,oj->o",a[:,c],C,a[:,c]))
    return np.array([1,*ratios])@np.array(vals)
fits=[]
for padding in [False,True]:
    for fixed_cutoff in [1/128,1/64,1/32,None]:
        def unpack(p):
            if fixed_cutoff is None:
                return p[0],np.exp(p[1]),np.exp(p[2:])
            return p[0],fixed_cutoff,np.exp(p[1:])
        def obj(p):
            alpha,cutoff,ratios=unpack(p)
            lv=np.log(V(alpha,cutoff,ratios,padding))
            return np.var(lv)
        p=[3.2]
        bounds=[(1.5,4.5)]
        if fixed_cutoff is None:
            p+=[np.log(1/64)]; bounds += [(np.log(1/128),np.log(1/8))]
        p+=list(np.log([.073,.018]))
        bounds += [(np.log(.01),np.log(.3)),(np.log(.002),np.log(.15))]
        res=minimize(obj,p,bounds=bounds,method="L-BFGS-B",
                     options={"maxiter":200,"ftol":1e-13})
        alpha,cutoff,ratios=unpack(res.x)
        fits.append([float(padding),alpha,cutoff,*ratios,np.sqrt(res.fun)])
        print("padding",padding,"fixed cutoff",fixed_cutoff,
              "alpha/cutoff/colour ratios/log-energy dispersion:",
              np.round(fits[-1][1:],7))
np.save("/work/spectral_metric_fits.npy",np.array(fits))
