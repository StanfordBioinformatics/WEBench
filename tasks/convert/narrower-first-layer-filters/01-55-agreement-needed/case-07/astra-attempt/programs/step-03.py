# WHY: Inspect downstream weight importance and sensitivity of source-kernel
# spectral energies to analytic smoothness assumptions, without running any network.
import numpy as np

s = np.load("/work/source_weights.npz")
a = np.load("/work/projection_analysis.npz")
w = s["conv1_w"].reshape(32,3,15)
w2 = s["conv2_w"]
row_scale = np.linalg.norm(w2.reshape(64,-1),axis=1)
wn2 = w2 / row_scale[:,None,None,None]
importance = np.sum(wn2**2,axis=(0,2,3))
importance /= importance.mean()
print("conv2 normalized incoming energies")
print(np.round(importance,3))
print("correlation(log baseline kernel energy, log importance)",
      np.corrcoef(np.log(a["e_source"]),np.log(importance))[0,1])

coords=a["coords"]
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
foot=np.sinc(fx/(2*np.pi))**2*np.sinc(fy/(2*np.pi))**2
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
u=np.ones(3)/np.sqrt(3)
wl=np.einsum("ocp,c->op",w,u)
wc=w-wl[:,None,:]*u[None,:,None]
def corr(exp,blur):
    ps=(r2+(2*np.pi/64)**2)**(-exp/2)*foot*np.exp(-blur**2*r2)
    c=np.fft.ifft2(ps).real
    c/=c[0,0]
    return c[dy%N,dx%N],c[0,1]
for exp,blur,rho in [(2.2,0.,.8),(2.6,0.,.8),(3.,0.,.8),
                     (2.2,.4,.8),(2.6,.4,.8),(2.2,0.,.9),
                     (2.6,0.,.9),(3.,0.,.9)]:
    cl,c1=corr(exp,blur)
    cc,_=corr(exp+.4,blur)
    en=((1+2*rho)*np.einsum("op,pq,oq->o",wl,cl,wl)
        +(1-rho)*np.einsum("ocp,pq,ocq->o",wc,cc,wc))
    print("prior (exponent, blur, RGB rho)",(exp,blur,rho),
          "one-pixel corr",round(c1,3),
          "std(log spectral energy)",round(np.std(np.log(en)),3),
          "std(log energy/importance)",round(np.std(np.log(en/importance)),3))
    print("energies",np.round(en,2))
