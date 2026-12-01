# WHY: Check sensitivity of a weight-derived spectral metric to channel-gain assumptions.
# Targets here are weight norms, not network behavior or data.
import numpy as np
from scipy.optimize import nnls
s=np.load("/work/source_weights.npz")
w=s["conv1_w"]
u=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
u/=np.linalg.norm(u,axis=1,keepdims=True)
v=np.einsum("kc,ocij->okij",u,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=xy[:,None,:]-xy[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
dc=v.sum(axis=2)**2
a2=s["conv2_w"]**2
down=a2.sum(axis=(0,2,3))
down/=down.mean()
rownorm=a2.sum(axis=(1,2,3))
down_normalized=(a2/rownorm[:,None,None,None]).sum(axis=(0,2,3))
down_normalized/=down_normalized.mean()
print("outgoing channel norm-squared proxies:")
print(np.round(down,3))
print(np.round(down_normalized,3))
results=[]
for alpha in np.arange(2.0,3.61,0.1):
    for blur in np.arange(0.,0.71,0.05):
        spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
        spec[0,0]=0
        cov=np.fft.ifft2(spec).real
        cov/=cov[0,0]
        C=cov[delta[:,:,0]%N,delta[:,:,1]%N]
        Q=np.einsum("oci,ij,ocj->oc",v,C,v)
        A=np.concatenate([dc,Q],axis=1)
        for name,target in [("unit",np.ones(32)),("outgoing",down),
                            ("row_normalized",down_normalized),
                            ("halfway",0.5+0.5*down_normalized)]:
            amps,_=nnls(A,np.asarray(target))
            rms=np.sqrt(np.mean((A@amps-target)**2))
            results.append((rms,name,alpha,blur,amps,A@amps))
for name in ["unit","outgoing","row_normalized","halfway"]:
    best=min((r for r in results if r[1]==name),key=lambda r:r[0])
    print(name, "best RMS, alpha, blur:",best[0],best[2],best[3],
          "amplitudes:",np.round(best[4],4))
    if name=="unit":
        print("correlation with outgoing proxy:", np.corrcoef(best[5],down)[0,1])
        print("correlation with row-normalized proxy:",np.corrcoef(best[5],down_normalized)[0,1])
