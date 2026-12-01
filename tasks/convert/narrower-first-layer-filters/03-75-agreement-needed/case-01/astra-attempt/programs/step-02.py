# WHY: Measure only weight-tensor geometry and analytic spatial-frequency energies.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
v=D["conv2_w"]
q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
q/=np.linalg.norm(q,axis=1,keepdims=True)
wc=np.einsum("ac,ocij->oaij",q,w)
print("Filter: norm, colour-mode squared norms, downstream input-column norm")
for i in range(32):
    print(i, np.round(np.linalg.norm(w[i]),3),
          np.round(np.sum(wc[i]**2,axis=(1,2)),3),
          round(float(np.linalg.norm(v[:,i])),3))
print("conv2 spatial energy:\n",np.round(np.sum(v*v,axis=(0,1)),2))
for axis in (2,3):
    a=np.take(v,range(v.shape[axis]-1),axis=axis)
    b=np.take(v,range(1,v.shape[axis]),axis=axis)
    print("conv2 neighboring-weight correlation axis",axis, np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))

# A Fourier-domain smoothness metric, not an image or a network evaluation.
N=256
fy=np.fft.fftfreq(N)[:,None]
fx=np.fft.fftfreq(N)[None,:]
r2=fx*fx+fy*fy
pts=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=pts[:,None]-pts[None,:]
wf=wc.reshape(32,3,15)
for alpha,blur in [(2.,0.),(2.,.4),(2.,.65),(2.4,0.),(2.4,.4),(2.8,0.)]:
    spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi*np.pi*blur**2*r2)
    cov=np.fft.ifft2(spec).real
    cov/=cov[0,0]
    S=cov[delta[:,:,0]%N,delta[:,:,1]%N]
    energies=np.einsum("ocp,pq,ocq->oc",wf,S,wf)
    print("alpha/blur",alpha,blur,"spatial correlations",
          np.round([cov[0,1],cov[0,2],cov[1,1]],4))
    for rho in (.8,.9,.95,.98):
        e=energies@np.array([1+2*rho,1-rho,1-rho])
        print("rho",rho,"geometric mean energy",round(float(np.exp(np.log(e).mean())),3),
              "log-energy spread",round(float(np.std(np.log(e))),3),
              "range",np.round([e.min(),e.max()],3))
