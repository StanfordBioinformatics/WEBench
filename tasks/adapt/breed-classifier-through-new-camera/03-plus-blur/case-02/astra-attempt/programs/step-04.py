# WHY: Compute a weights-only projection of convolution kernels through the known blur operator.
import numpy as np
from scipy.linalg import solve
from collections import Counter

d = np.load("/work/source_arrays.npz")
h = d["cam_blur"]
K = d["conv1_w"].reshape(32,3,15)

# A fixed scale-free spatial metric, regularized at the 64-pixel image scale.
N = 512
w = 2*np.pi*np.fft.fftfreq(N)
spectrum = 1/(w[:,None]**2 + w[None,:]**2 + (2*np.pi/64)**2)
cov = np.fft.ifft2(spectrum).real
cov /= cov[0,0]
print("reference kernel metric, correlations at distances 0..5:", cov[0,:6])

dy = np.arange(-6,7)
dx = np.arange(-7,8)
Y, X = np.meshgrid(dy, dx, indexing="ij")
Y, X = Y.ravel(), X.ravel()
taps = [(y,x) for y in range(-1,2) for x in range(-2,3)]
A0 = np.zeros((15,len(Y)))
V0 = np.zeros_like(A0)
for t,(ty,tx) in enumerate(taps):
    hit = (np.abs(Y-ty)<=5)&(np.abs(X-tx)<=5)
    A0[t,hit] = h[Y[hit]-ty+5]*h[X[hit]-tx+5]
    V0[t,(Y==ty)&(X==tx)] = 1

def reflect(a):
    a = np.asarray(a)
    return np.where(a<0,-a,np.where(a>63,126-a,a))

def classes(offsets):
    result = {}
    for center in range(0,64,2):
        coords=reflect(center+offsets)
        key=tuple(coords-coords[0])
        valid=tuple((center+t>=0 and center+t<64) for t in
                    (range(-1,2) if len(offsets)==13 else range(-2,3)))
        key=(key,valid)
        if key in result:
            result[key][1]+=1
        else:
            result[key]=[center,1]
    return list(result.values())

G=np.zeros((15,15)); Q=np.zeros((15,15)); T=np.zeros((15,15))
meanmask=np.zeros(15)
for cy,ny in classes(dy):
    for cx,nx in classes(dx):
        yy=reflect(cy+Y); xx=reflect(cx+X)
        C=cov[(yy[:,None]-yy[None,:])%N,(xx[:,None]-xx[None,:])%N]
        mask=np.array([0<=cy+ty<64 and 0<=cx+tx<64 for ty,tx in taps],float)
        A=A0*mask[:,None]; V=V0*mask[:,None]
        mass=ny*nx/1024
        G+=mass*(A@C@A.T)
        Q+=mass*(A@C@V.T)
        T+=mass*(V@C@V.T)
        meanmask+=mass*mask

# Preserve each source kernel's DC exactly.
one=np.ones((15,1))
system=np.block([[G,one],[one.T,np.zeros((1,1))]])
rhs=np.vstack([Q,np.ones((1,15))])
P=solve(system,rhs,assume_a="sym")[:15]
Kp=K@P.T

# Tensor metric diagnostics, not sampled activations.
R=.85*np.ones((3,3))+.15*np.eye(3)
target=np.einsum("aci,cd,adj,ij->a",K,R,K,T)
effective=np.einsum("aci,cd,adj,ij->a",Kp,R,Kp,G)
cross=np.einsum("aci,cd,adj,ij->a",Kp,R,K,Q)
error=target+effective-2*cross
coherence=cross/np.sqrt(target*effective)
print("projection matrix condition:", np.linalg.cond(G))
print("kernel norm multiplier:", np.linalg.norm(Kp)/np.linalg.norm(K))
print("aggregate relative squared operator error:", error.sum()/target.sum())
print("aggregate effective/target spectral energy:", effective.sum()/target.sum())
print("per-filter coherence:", np.round(coherence,3))
print("per-filter spectral norm ratio:", np.round(np.sqrt(effective/target),3))
print("DC preservation error:", np.max(np.abs(Kp.sum(-1)-K.sum(-1))))
np.savez("/work/spatial_projection.npz", Kp=Kp.reshape(32,3,3,5),
         P=P,G=G,Q=Q,T=T,R=R,meanmask=meanmask,
         target=target,effective=effective,cross=cross)
