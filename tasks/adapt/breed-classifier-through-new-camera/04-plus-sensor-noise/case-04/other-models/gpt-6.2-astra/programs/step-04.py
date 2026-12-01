# WHY: Project folded conv1 biases onto its DC weight subspace; inspect kernel powers in natural-image frequency bands.
import numpy as np
w=W['conv1_w']; b=W['conv1_b']; s=w.sum(axis=(2,3))
mu=np.linalg.lstsq(s,-b,rcond=None)[0]
print('standardized mean from folded bias, rgb units',mu,mu/4+.5)
print('bias projection residual rms', np.linalg.norm(b+s@mu)/np.sqrt(32))
om=2*np.pi*np.fft.fftfreq(96); r=np.hypot(om[:,None],om[None,:])/np.pi
ft=np.fft.fft2(w,s=(96,96))
lum=abs(ft.sum(1))**2
chrp=(abs(ft)**2).sum(1)-lum/3
print('Fourier avg power |sum(rgb)|^2 for conv1; bands in cycles/pixel * 2')
print(np.round(np.stack([lum[:,:, :][:,hh].mean(-1) for hh in [r<.05,(r>=.05)&(r<.2),(r>=.2)&(r<.5),(r>=.5)&(r<.85),r>=.85]],axis=1),1))
