# WHY: Extract weight-only calibration statistics from folded first-layer biases and kernels; least squares is solely between supplied weight tensors.
import numpy as np
from scipy.optimize import lsq_linear
z = np.load("/work/source_arrays.npz")
K, b = z["conv1_w"], z["conv1_b"]
# Exact average validity of each tap for the source's stride-2, zero-padded first convolution.
vh = np.array([np.mean((2*np.arange(32)+h >= 0) & (2*np.arange(32)+h < 64)) for h in range(-1,2)])
vw = np.array([np.mean((2*np.arange(32)+w >= 0) & (2*np.arange(32)+w < 64)) for w in range(-2,3)])
dc = np.einsum("ochw,h,w->oc",K,vh,vw)
mu, *_ = np.linalg.lstsq(dc,-b,rcond=None)
res = b + dc@mu
print("bias/DC alignment coefficients:", mu)
print("corresponding physical RGB reference:", .5+.25*mu)
print("bias residual norm / original:", np.linalg.norm(res), np.linalg.norm(b))
print("bias residuals:", np.round(res,4))

N=256
w=2*np.pi*np.fft.fftfreq(N)
L=4*np.sin(w[:,None]/2)**2+4*np.sin(w[None,:]/2)**2
yy,xx=np.meshgrid(w,w,indexing="ij")
ph=np.exp(1j*(yy[...,None,None]*np.arange(-1,2)[None,None,:,None]+xx[...,None,None]*np.arange(-2,3)[None,None,None,:]))
KF=np.einsum("ochw,ijhw->ijoc",K,ph,optimize=True)
pl=abs(KF.sum(axis=-1))**2
pc=(abs(KF)**2).sum(axis=-1)
Sc=(.08**2+L)**(-1.5)*np.exp(-.25*L)
Sc/=Sc.mean()
ec=np.mean(Sc[...,None]*pc,axis=(0,1))
rows=[]
for beta in np.arange(1.8,3.21,.1):
    Sl=(.05**2+L)**(-beta/2)*np.exp(-.25*L)
    Sl/=Sl.mean()
    el=np.mean(Sl[...,None]*pl,axis=(0,1))
    features=np.stack([el,ec],axis=1)
    coeff=lsq_linear(features,np.ones(32),bounds=(0,np.inf)).x
    residual=features@coeff-1
    rows.append((np.mean(residual**2),float(beta),*coeff))
print("best weight-norm balancing models (residual, beta, luma coefficient, chroma coefficient):")
for row in sorted(rows)[:8]:
    print(np.round(row,6))
np.savez("/work/weight_statistics.npz",mu=mu,dc=dc,bias_residual=res)
