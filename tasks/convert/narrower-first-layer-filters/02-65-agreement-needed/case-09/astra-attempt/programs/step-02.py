# WHY: Analyze filter quadratic forms under analytic spatial covariances; no images or network evaluations are used.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
v=w.reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
N=256
om=2*np.pi*np.fft.fftfreq(N)
oy,ox=np.meshgrid(om,om,indexing="ij")
r2=ox**2+oy**2
L=np.ones((3,3))/3
C=L + .12*(np.eye(3)-L)
sel=np.array([j for j,(y,x) in enumerate(pos) if abs(x)<=1])
def cov(alpha,blur,k0=.05):
    p=(r2+k0*k0)**(-alpha/2)*np.exp(-blur*blur*r2)
    c=np.fft.ifft2(p).real
    c/=c[0,0]
    ds=pos[:,None,:]-pos[None,:,:]
    S=c[ds[:,:,0]%N,ds[:,:,1]%N]
    return S,c
def energies(S,C):
    return np.einsum("oci,cd,ij,odj->o",v,C,S,v)
print("Spatial prior: alpha blur r1 r2; filter-energy geometric spread, range; projection energy retained")
for a in [2.0,2.4,2.8,3.2]:
    for blur in [0,.35,.55]:
        S,c=cov(a,blur)
        E=energies(S,C)
        P=np.linalg.solve(S[np.ix_(sel,sel)],S[sel,:])
        u=np.einsum("oci,ji->ocj",v,P)
        Ep=np.einsum("oci,cd,ij,odj->o",u,C,S[np.ix_(sel,sel)],u)
        print(a,blur,round(c[0,1],4),round(c[0,2],4),
              round(np.std(np.log(E))/2,3),
              np.round(np.sqrt(E).min(),3),np.round(np.sqrt(E).max(),3),
              round(np.mean(Ep/E),3), round(np.min(Ep/E),3))
print("Conv2 input-channel norms")
print(np.round(np.sqrt((D["conv2_w"]**2).sum(axis=(0,2,3))),3))
print("First-layer channel-summed filters 12 through 31:")
print(np.round(w[12:].sum(axis=1),3))
S,c=cov(2.4,.35)
P=np.linalg.solve(S[np.ix_(sel,sel)],S[sel,:])
print("Example predictor for outer middle-row left pixel:")
print(np.round(P[:,5].reshape(3,3),4))
print("Example predicted source filter RMS:")
print(np.round(np.sqrt(energies(S,C)),3))
