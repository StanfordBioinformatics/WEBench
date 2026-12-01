# WHY: Examine relationships among stored first-layer weights and biases; this is least squares between weight tensors, not activation fitting.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]
b=D["conv1_b"]
dc=K.sum(axis=(2,3))
m=np.linalg.lstsq(dc,-b,rcond=None)[0]
fit=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),b,rcond=None)[0]
print("Zero common BN-shift estimate, standardized mean:",m,"pixel mean:",.5+.25*m)
print("Residual RMS:",np.sqrt(np.mean((b+dc@m)**2)))
print("Free common BN-shift estimate:",fit,"pixel mean:",.5+.25*fit[:3])
print("Residual RMS:",np.sqrt(np.mean((b+dc@fit[:3]-fit[3])**2)))
print("Bias residuals with common shift:", np.round(b+dc@fit[:3],3))
# Kernel spectral energies in a fixed, image-independent 1/f^2.2 metric.
N=128
freq=2*np.pi*np.fft.fftfreq(N)
u,v=np.meshgrid(freq,freq,indexing="ij")
S=(.10**2 + 4*np.sin(u/2)**2+4*np.sin(v/2)**2)**(-1.1)
S/=S.mean()
KF=np.fft.fft2(K,s=(N,N),axes=(-2,-1))
luma=KF.sum(axis=1)/np.sqrt(3)
chrom=KF-luma[:,None]/np.sqrt(3)
El=np.mean(np.abs(luma)**2*S,axis=(-2,-1))
Ec=np.mean(np.sum(np.abs(chrom)**2,axis=1)*S,axis=(-2,-1))
print("Luma and chroma kernel metric energies:")
print(np.round(np.column_stack([El,Ec]),4))
np.savez("/work/weight_diagnostics.npz", mean_zero=m,mean_common=fit[:3],
         bn_common=fit[3],luma_energy=El,chroma_energy=Ec)
