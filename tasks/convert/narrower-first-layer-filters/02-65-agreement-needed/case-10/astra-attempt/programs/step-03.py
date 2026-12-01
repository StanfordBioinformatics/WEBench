# WHY: Compare kernel quadratic forms under analytic spatial/colour metrics.
# These are weight-tensor calculations, not sampled images or network activations.
import numpy as np
W=np.load("/work/source_weights.npz")
w=W["conv1_w"].reshape(32,3,15)
lum=w.sum(axis=1)/np.sqrt(3)
chrw=w-lum[:,None,:]/np.sqrt(3)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
N=256
freq=np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
f2=fx*fx+fy*fy
def cov(alpha,f0=1/64,blur=.35):
    p=(f2+f0*f0)**(-alpha/2)*np.exp(-4*np.pi**2*blur**2*f2)
    c=np.fft.ifft2(p).real
    c/=c[0,0]
    return c[dy%N,dx%N], c
for al,ac,r in [(2,2,.04),(2.4,2.8,.04),(2.8,3.2,.04),(3,3,.04),(2.4,2.8,.1)]:
    kl,cl=cov(al);kc,cc=cov(ac)
    e=np.einsum("ni,ij,nj->n",lum,kl,lum)+r*np.einsum("nci,ij,ncj->n",chrw,kc,chrw)
    print("alpha_l,alpha_c,colour_ratio:",al,ac,r)
    print("luma lag 1,2:",np.round(cl[0,1:3],4),"chroma lag 1,2:",np.round(cc[0,1:3],4))
    print("relative metric norms squared:",np.round(e/np.exp(np.log(e).mean()),3))
    print("log-energy SD:",round(float(np.std(np.log(e))),4))
np.savez("/work/metric_geometry.npz",coords=coords)
