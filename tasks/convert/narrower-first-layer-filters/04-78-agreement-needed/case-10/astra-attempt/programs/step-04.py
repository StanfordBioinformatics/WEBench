# WHY: Compute kernel quadratic forms under analytic spectral metrics.
# No images, network outputs, or hidden activations are computed.
import numpy as np
from scipy.optimize import nnls
s=np.load("/work/source_weights.npz")
w=s["conv1_w"]
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
U/=np.linalg.norm(U,axis=1,keepdims=True)
v=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=xy[:,None,:]-xy[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
keep=np.array([i for i,(y,x) in enumerate(xy) if abs(x)<=1])
dc=np.sum(v,axis=2)**2
print("alpha blur  corr1,corr2 | unit-BN weight-fit RMS | amplitudes (DC x3, texture x3)")
records=[]
for alpha in [1.5,2.,2.5,3.,3.5]:
    for blur in [0.,0.35,0.6]:
        spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
        spec[0,0]=0
        cov=np.fft.ifft2(spec).real
        cov/=cov[0,0]
        C=cov[delta[:,:,0]%N,delta[:,:,1]%N]
        norms=np.einsum("oci,ij,ocj->oc",v,C,v)
        A=np.concatenate([dc,norms],axis=1)
        amps,_=nnls(A,np.ones(32))
        pred=A@amps
        err=np.sqrt(np.mean((pred-1)**2))
        records.append((err,alpha,blur,amps,pred,C))
        print(alpha,blur, np.round([cov[0,1],cov[0,2]],3),
              round(err,4), np.round(amps,3))
records.sort(key=lambda r:r[0])
print("best weight-only equalization diagnostic:",records[0][:4])
print("per-filter squared metric norms at diagnostic optimum:", np.round(records[0][4],3))
for alpha,blur in [(2.,0.35),(2.5,0.35),(3.,0.35)]:
    rec=next(r for r in records if r[1]==alpha and r[2]==blur)
    C=rec[-1]
    T=np.linalg.solve(C[np.ix_(keep,keep)],C[keep,:])
    print("alpha",alpha,"blur",blur,"outer-middle pixel coefficient map:")
    print(np.round(T[:,5].reshape(3,3),4))
    # Weight residual fractions are strictly kernel quadratic-form diagnostics.
    p=np.einsum("ij,ocj->oci",T,v)
    a=rec[3]
    num=np.sum((np.sum(v,axis=2)**2)*a[:3],axis=1)+np.sum(
        np.einsum("oci,ij,ocj->oc",v,C,v)*a[3:],axis=1)
    den=np.sum((np.sum(p,axis=2)**2)*a[:3],axis=1)+np.sum(
        np.einsum("oci,ij,ocj->oc",p,C[np.ix_(keep,keep)],p)*a[3:],axis=1)
    print("norm ratios projected/source:",np.round(np.sqrt(den/num),3))
