# WHY: Estimate a spectral metric from folded-weight norm balance only; this objective contains no examples or network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dif=pos[:,None,:]-pos[None,:,:]
N=128; f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
pixel=(np.sinc(fx)*np.sinc(fy))**2
mask=np.array([((pos[:,0]+y>=0)&(pos[:,0]+y<64)&
                (pos[:,1]+x>=0)&(pos[:,1]+x<64))
               for y in range(0,64,2) for x in range(0,64,2)],float)
MM=mask.T@mask/len(mask)
def energies(alpha,blur,ratios,cutoff=1/64,padding=True):
    vals=[]
    for c in range(3):
        S=(r2+cutoff**2)**(-(alpha+(0.6 if c else 0))/2)
        S*=pixel*np.exp(-4*np.pi**2*blur**2*r2)
        cov=np.fft.ifft2(S).real; cov/=cov[0,0]
        C=cov[dif[:,:,0]%N,dif[:,:,1]%N]
        if padding: C=C*MM
        vals.append(np.einsum("oi,ij,oj->o",a[:,c],C,a[:,c]))
    return np.array([1,*ratios])@np.array(vals)
def fit(fixed_alpha=None, fixed_blur=None, padding=True):
    # Relative colour metric and (where free) spectral shape are inferred
    # from dispersion of folded-kernel squared norms.
    def unpack(p):
        i=0
        alpha=fixed_alpha
        if alpha is None: alpha=p[i]; i+=1
        blur=fixed_blur
        if blur is None: blur=p[i]; i+=1
        return alpha,blur,np.exp(p[i:i+2])
    p=[]; bounds=[]
    if fixed_alpha is None: p+=[2.8]; bounds+=[(1.5,3.8)]
    if fixed_blur is None: p+=[.35]; bounds+=[(0,1)]
    p+=list(np.log([.20/2.75,.05/2.75]))
    bounds += [(np.log(.01),np.log(.3)),(np.log(.002),np.log(.15))]
    def obj(p):
        alpha,blur,ratios=unpack(p)
        lv=np.log(energies(alpha,blur,ratios,padding=padding))
        return np.mean((lv-lv.mean())**2)
    result=minimize(obj,p,bounds=bounds,method="L-BFGS-B",
                    options={"maxiter":200,"ftol":1e-13})
    alpha,blur,ratios=unpack(result.x)
    return alpha,blur,ratios,np.sqrt(result.fun),result.success
for padding in [False,True]:
    print("\nInclude padding in folded-kernel metric:",padding)
    for alpha,blur in [(None,0),(2.0,None),(2.4,None),(2.8,None),(3.0,None),(None,None)]:
        print("Fixed alpha, blur:",alpha,blur,"; fitted:",fit(alpha,blur,padding))
