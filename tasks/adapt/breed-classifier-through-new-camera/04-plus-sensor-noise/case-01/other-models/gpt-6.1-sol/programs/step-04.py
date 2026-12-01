# WHY: Inspect source-filter spectra and bias structure; no network inputs or activations are computed.
import numpy as np
D=np.load('/work/source_arrays.npz')
w=D['conv1_w']
s=w.sum(axis=(2,3))
mu=np.linalg.lstsq(s,-D['conv1_b'],rcond=None)[0]
print("Bias-derived standardized color center:",mu,"pixel center:",.5+.25*mu)
print("Bias residual RMS:",np.sqrt(np.mean((s@mu+D['conv1_b'])**2)))
print("Original bias RMS:",np.sqrt(np.mean(D['conv1_b']**2)))
print("Channel weight Gram:\n",np.einsum('ochw,odhw->cd',w,w))
F=np.fft.fft2(w,s=(128,128),axes=(-2,-1))
P=np.einsum('ocyx,odyx->yxcd',F.conj(),F)
for iy,ix in [(0,0),(0,8),(8,8),(0,16),(16,16),(0,32),(32,32),(0,64),(64,64)]:
    p=P[iy,ix]
    print("frequency",(iy,ix),"precision eigenvalues",np.round(np.linalg.eigvalsh(p),3),
          "luma precision", round(np.real(p.sum()/3),3))
S=np.linalg.inv(P)
scale=32/3
cov=np.real(S.mean(axis=(0,1)))*scale
print("Inverse-filter spectrum implied pixel covariance:\n",cov)
print("pixel standard deviations",np.sqrt(np.diag(cov))/4)
print("color correlation:\n",cov/np.sqrt(np.diag(cov)[:,None]*np.diag(cov)[None,:]))
v=np.einsum('ocyx,yxcd,odyx->o',F,S,F.conj()).real/(128**2)*scale
print("Implied filter energy range",v.min(),v.max(), "mean",v.mean())
np.savez('/work/weight_analysis.npz',bias_mu=mu, spectral_cov=cov)
