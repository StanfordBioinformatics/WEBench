# WHY: Analyze weights-only deblurring projections under several fixed spatial metrics.
import numpy as np
from scipy.linalg import solve

d=np.load("/work/source_arrays.npz")
base=np.load("/work/spatial_projection.npz")
h=d["cam_blur"]; K=d["conv1_w"].reshape(32,3,15)
N=512; w=2*np.pi*np.fft.fftfreq(N)
rho2=w[:,None]**2+w[None,:]**2+(2*np.pi/64)**2
Y,X=np.meshgrid(np.arange(-6,7),np.arange(-7,8),indexing="ij")
Y=Y.ravel(); X=X.ravel()
taps=[(y,x) for y in range(-1,2) for x in range(-2,3)]
A0=np.zeros((15,len(Y))); V0=np.zeros_like(A0)
for t,(ty,tx) in enumerate(taps):
    hit=(np.abs(Y-ty)<=5)&(np.abs(X-tx)<=5)
    A0[t,hit]=h[Y[hit]-ty+5]*h[X[hit]-tx+5]
    V0[t,(Y==ty)&(X==tx)]=1
def reflect(a):
    return np.where(a<0,-a,np.where(a>63,126-a,a))
# Cache the few distinct boundary geometries, with their exact multiplicities.
geometries={}
for cy in range(0,64,2):
    for cx in range(0,64,2):
        yy=reflect(cy+Y); xx=reflect(cx+X)
        mask=np.array([0<=cy+ty<64 and 0<=cx+tx<64 for ty,tx in taps],float)
        key=(tuple(yy-yy[0]),tuple(xx-xx[0]),tuple(mask))
        if key in geometries:
            geometries[key][-1]+=1
        else:
            geometries[key]=[(yy[:,None]-yy[None,:])%N,
                             (xx[:,None]-xx[None,:])%N,
                             A0*mask[:,None], V0*mask[:,None], 1]
R=base["R"]
saved={}
for alpha in [2.,2.5,3.]:
    cov=np.fft.ifft2(rho2**(-alpha/2)).real
    cov/=cov[0,0]
    G=np.zeros((15,15)); Q=np.zeros((15,15)); T=np.zeros((15,15))
    for yi,xi,A,V,count in geometries.values():
        C=cov[yi,xi]; mass=count/1024
        G+=mass*(A@C@A.T); Q+=mass*(A@C@V.T); T+=mass*(V@C@V.T)
    one=np.ones((15,1))
    P=solve(np.block([[G,one],[one.T,np.zeros((1,1))]]),
            np.vstack([Q,np.ones((1,15))]),assume_a="sym")[:15]
    Kp=K@P.T
    target=np.einsum("aci,cd,adj,ij->a",K,R,K,T)
    effective=np.einsum("aci,cd,adj,ij->a",Kp,R,Kp,G)
    cross=np.einsum("aci,cd,adj,ij->a",Kp,R,K,Q)
    print("alpha",alpha,"neighbor correlation",cov[0,1],
          "kernel norm multiplier",np.linalg.norm(Kp)/np.linalg.norm(K),
          "relative error",(target+effective-2*cross).sum()/target.sum(),
          "effective/target energy",effective.sum()/target.sum())
    print("source spectral norms:",np.round(np.sqrt(target),3))
    print("projected/target norms:",np.round(np.sqrt(effective/target),3))
    tag=str(alpha).replace(".","_")
    for key,val in dict(Kp=Kp,P=P,G=G,Q=Q,T=T,target=target,
                        effective=effective,cross=cross).items():
        saved[tag+"_"+key]=val
np.savez("/work/smoothness_analysis.npz",**saved)
print("conv2 input-channel weight norms:",
      np.round(np.sqrt((d["conv2_w"]**2).sum((0,2,3))),3))
