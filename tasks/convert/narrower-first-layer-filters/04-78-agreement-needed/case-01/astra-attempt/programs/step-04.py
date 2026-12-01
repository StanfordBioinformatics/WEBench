# WHY: Calculate analytic frequency-weighted kernel energies and projection coefficients, with no images or network evaluations.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",rgb,w).reshape(32,3,15)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.flatnonzero(np.abs(coords[:,1])<=1)
n=512
f=2*np.pi*np.fft.fftfreq(n)
r2=f[:,None]**2+f[None,:]**2
def covariance(alpha, blur):
    spectrum=(r2+.08**2)**(-alpha/2)*np.exp(-blur**2*r2)
    ac=np.fft.ifft2(spectrum).real
    ac/=ac[0,0]
    d=coords[:,None,:]-coords[None,:,:]
    return ac[d[:,:,0]%n,d[:,:,1]%n]
colvar=np.array([1.,.10,.03])
for alpha in [1.8,2.,2.2,2.4,2.6,2.8]:
    C=covariance(alpha,.3)
    A=C[np.ix_(keep,keep)]
    B=C[np.ix_(keep,np.arange(15))]
    q=np.linalg.solve(A,np.ones(9))
    P=np.linalg.solve(A,B)
    P+=q[:,None]*(1-P.sum(axis=0))[None,:]/q.sum()
    wp=np.einsum("ij,ocj->oci",P,wc)
    srcE=np.einsum("oci,ij,ocj,c->o",wc,C,wc,colvar)
    dstE=np.einsum("oci,ij,ocj,c->o",wp,A,wp,colvar)
    cross=np.einsum("oci,ij,ocj,c->o",wp,B,wc,colvar)
    corr=cross/np.sqrt(srcE*dstE)
    print("\nalpha",alpha,"adjacent correlation",round(C[7,8],4))
    print("source energy",np.round(srcE,3))
    print("relative energy",np.round(dstE/srcE,3))
    print("metric correlation",np.round(corr,3))
    print("left outer middle-column projection:\n",np.round(P[:,5].reshape(3,3),3))
