# WHY: Compute frequency-weighted filter norms and geometric projection losses using analytic spectral metrics only.
import numpy as np
from scipy.linalg import block_diag
w = np.asarray(W["conv1_w"])
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep = np.flatnonzero(np.abs(coords[:,1])<=1)
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
lum = w.sum(axis=1)/np.sqrt(3)
lflat=lum.reshape(32,15)
cflat=w.reshape(32,3,15)-lum[:,None,:,:].reshape(32,1,15)/np.sqrt(3)
def covariance(alpha,blur=0.0,knee=0.08):
    sp=(r2+knee*knee)**(-alpha/2)*np.exp(-blur*blur*r2)
    ac=np.fft.ifft2(sp).real
    ac/=ac[0,0]
    delta=coords[:,None,:]-coords[None,:,:]
    return ac[delta[:,:,0]%N,delta[:,:,1]%N],ac
for alpha in [2.0,2.5,3.0,3.5]:
    C,ac=covariance(alpha,0.25)
    El=np.einsum("oi,ij,oj->o",lflat,C,lflat)
    Ec=np.einsum("oci,ij,ocj->o",cflat,C,cflat)
    total=2.8*El+0.1*Ec
    P=np.linalg.solve(C[np.ix_(keep,keep)],C[keep])
    Cp=C-C[:,keep]@P
    lost=2.8*np.einsum("oi,ij,oj->o",lflat,Cp,lflat)+0.1*np.einsum("oci,ij,ocj->o",cflat,Cp,cflat)
    print("\nalpha",alpha,"C(dx=1,2)",np.round([ac[0,1],ac[0,2]],4))
    print("filter metric energies:",np.round(total,3))
    print("relative residual RMS:",np.round(np.sqrt(np.maximum(lost,0)/total),3))
    print("projection of middle-row left outer coefficient onto 3x3:")
    print(np.round(P[:,5].reshape(3,3),4))
np.savez("/work/geometry.npz",coords=coords,keep=keep)
