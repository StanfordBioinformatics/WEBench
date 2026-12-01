# WHY: Calibrate an analytic kernel metric from weight-norm balance alone.
# The objectives compare weight norms, not examples, activations, or outputs.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
Q=np.load("/work/spectral_analysis.npz")["Q"]
wc=np.einsum("ocuv,ca->oauv",S["conv1_w"],Q).reshape(32,3,15)
down=np.sqrt(np.sum(S["conv2_w"]**2,axis=(0,2,3)))
down/=np.exp(np.mean(np.log(down)))
xy=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
d=xy[:,None]-xy[None,:]
N=128
f=np.fft.fftfreq(N)*2*np.pi
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx**2+fy**2
pixel=np.sinc(fx/(2*np.pi))**2*np.sinc(fy/(2*np.pi))**2
logr=np.log(r2+(2*np.pi/64)**2)
def mats(alpha,blur):
    ans=[]
    for a in [alpha,alpha+.5,alpha+.5]:
        spec=np.exp(-a/2*logr-blur*r2)*pixel
        c=np.fft.ifft2(spec).real
        ans.append(c[d[:,:,0]%N,d[:,:,1]%N]/c[0,0])
    return np.array(ans)
def residual(p,t,free_blur):
    alpha=p[0]; blur=p[1] if free_blur else 0.
    amps=np.exp(p[2:5])
    C=mats(alpha,blur)
    norms=np.sqrt(np.einsum("oai,aij,oaj,a->o",wc,C,wc,amps))
    return np.log(norms)-t*np.log(down)
for t in [0.,.5,1.]:
    for free_blur in [False,True]:
        if free_blur:
            lo=[1.5,0,-4,-7,-9]; hi=[3.8,.8,3,1,1]
        else:
            lo=[1.5,-1e-10,-4,-7,-9]; hi=[3.8,1e-10,3,1,1]
        res=least_squares(lambda p:residual(p,t,free_blur),
                          [2.75,0,np.log(2.65),np.log(.16),np.log(.04)],
                          bounds=(lo,hi),loss="soft_l1",f_scale=.15,
                          max_nfev=150,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        p=res.x
        print("Outgoing-norm exponent:",t,"extra blur:",free_blur)
        print(" alpha / blur-variance / colour metric scales:",
              p[0],p[1] if free_blur else 0.,np.exp(p[2:]))
        print(" log-norm residual RMS:",np.sqrt(np.mean(res.fun**2)))
        print(" ratios to target norms:",np.round(np.exp(res.fun),3))
        C=mats(p[0],p[1] if free_blur else 0.)
        print(" luminance spatial correlations at offsets 1,2:",
              C[0,7,8],C[0,7,9])
