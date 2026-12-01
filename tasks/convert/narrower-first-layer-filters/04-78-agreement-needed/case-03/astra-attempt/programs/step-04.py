# WHY: Refine a weight-derived spectral metric using only filter norms, weight products, and padding geometry.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
v=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=pos[:,None,0]-pos[None,:,0]
dx=pos[:,None,1]-pos[None,:,1]
centres=np.arange(0,64,2)
valid_y=(centres[:,None]+pos[None,:,0]>=0)&(centres[:,None]+pos[None,:,0]<64)
valid_x=(centres[:,None]+pos[None,:,1]>=0)&(centres[:,None]+pos[None,:,1]<64)
pad=(valid_y.T.astype(float)@valid_y/32)*(valid_x.T.astype(float)@valid_x/32)
v2=z["conv2_w"]
rn=np.sum(v2*v2,axis=(1,2,3))
print("conv2 row norm range:",np.sqrt(rn.min()),np.sqrt(rn.max()))
d0=np.sum(v2*v2,axis=(0,2,3))
d1=np.sum(v2*v2/rn[:,None,None,None],axis=(0,2,3))
ds={"raw_next":d0/d0.mean(),"row_normalized_next":d1/d1.mean(),"equal":np.ones(32)}
N=256
f=2*np.pi*np.fft.fftfreq(N)
rr=f[:,None]**2+f[None,:]**2
def cov(alpha,blur):
    s=(rr+(2*np.pi/128)**2)**(-alpha/2)*np.exp(-blur**2*rr)
    c=np.fft.ifft2(s).real
    c/=c[0,0]
    return c[dy%N,dx%N]
records=[]
for padded in [False,True]:
    for name,d in ds.items():
        def energies(t):
            a,blur,sl,sc=t
            cl=cov(a,blur)
            cc=cov(a+0.4,blur)
            if padded:
                cl=cl*pad
                cc=cc*pad
            el=np.einsum("oi,ij,oj->o",v[:,0],cl,v[:,0])
            ec=np.einsum("oki,ij,okj->o",v[:,1:],cc,v[:,1:])
            return np.exp(sl)*el+np.exp(sc)*ec
        def residual(t):
            return np.log(energies(t)/d)
        fit=least_squares(residual,[2.4,0.3,np.log(2.7),np.log(.065)],
                          bounds=([1.5,0,-3,-7],[3.3,.9,3,1]),
                          xtol=1e-10,ftol=1e-10,gtol=1e-10)
        a,bl,sl,sc=fit.x
        print("padding",padded,name,"alpha/blur/scales",
              np.round([a,bl,np.exp(sl),np.exp(sc)],4),
              "log norm dispersion",round(np.std(residual(fit.x)),4))
        records.append([float(padded),list(ds).index(name),a,bl,np.exp(sl),np.exp(sc),np.std(residual(fit.x))])
np.save("/work/metric_diagnostics.npy",np.array(records))
print("Padding factors, min/max:",pad.min(),pad.max())
print("next-channel normalized norms:")
print(np.round(d0/d0.mean(),3))
print(np.round(d1/d1.mean(),3))
