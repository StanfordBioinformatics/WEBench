# WHY: Compare analytic Fourier metrics on the supplied kernels, and inspect the resulting spatial projection maps.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",basis,w).reshape(32,3,15)
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
ix=np.array([i for i,(y,x) in enumerate(coords) if abs(x)<=1])
N=512
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def covmat(alpha,blur,k0=2*np.pi/64):
    power=(r2+k0*k0)**(-alpha/2)*np.exp(-blur**2*r2)
    C=np.fft.ifft2(power).real
    C/=C[0,0]
    diff=coords[:,None,:]-coords[None,:,:]
    return C[diff[:,:,0]%N,diff[:,:,1]%N], C
print("alpha blur | rho(1,0),rho(2,0) | norm spread log(std) | median source energy")
for alpha in [1.8,2.0,2.2,2.4,2.6]:
    for blur in [0,.35,.5]:
        G,C=covmat(alpha,blur)
        energies=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,np.array([2.7,.15,.15]))
        print(alpha,blur, np.round([C[0,1],C[0,2],np.std(np.log(np.sqrt(energies))),np.median(energies)],4))
G,C=covmat(2.2,.35)
H=G[np.ix_(ix,ix)]
T=np.linalg.solve(H,G[ix,:])
# Impose preservation of the DC coefficient of each spatial kernel.
hi=np.linalg.solve(H,np.ones(9))
T+=np.outer(hi/(hi.sum()),np.ones(15)-T.sum(axis=0))
print("DC-preserving projection for outer middle-row pixel at x=-2:")
print(np.round(T[:,5].reshape(3,3),5))
p=wc@T.T
Es=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,np.array([2.7,.15,.15]))
Et=np.einsum("ocp,pq,ocq,c->o",p,H,p,np.array([2.7,.15,.15]))
cross=np.einsum("ocp,pq,ocq,c->o",p,G[np.ix_(ix,np.arange(15))],wc,np.array([2.7,.15,.15]))
print("Per-filter [source Fourier energy, retained ratio, metric alignment]")
print(np.round(np.column_stack([Es,Et/Es,cross/np.sqrt(Et*Es)]),4))
