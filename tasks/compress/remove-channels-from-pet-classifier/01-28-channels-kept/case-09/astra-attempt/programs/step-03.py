# WHY: Compute joint weight-product spectra and tensor energies; no input samples or network activations are used.
import numpy as np
from scipy.linalg import eigh
D=np.load('/work/folded.npz'); A=D['A']; F=D['F']
K=A.reshape(128,128,7)
G5=np.load('/work/weight_structure.npz')['G5']
# A positive definite weight-space metric combines channel alignment and spatial smoothness.
Cch=.5*np.eye(128)+.5*G5
Csp=.5*np.eye(7)+.5*np.ones((7,7))
Gram=np.einsum('ick,cd,jdl,kl->ij',K,Cch,K,Csp,optimize=True)
r=np.sqrt(np.diag(Gram)); Corr=Gram/r[:,None]/r[None,:]
gam=np.asarray(W['bn6_gamma'],dtype=float)
beta=np.asarray(W['bn6_beta'],dtype=float)
eig,Q=eigh(Corr)
E=Q*np.sqrt(np.maximum(eig,1e-12))[None,:]
V=np.concatenate([gam[:,None]*E,beta[:,None]],axis=1)
norm=np.linalg.norm(V,axis=1); T=V/norm[:,None]; Co=T@T.T
B=F*norm[None,:]
G=B.T@B
print('metric nearest cosine quantiles',np.quantile((Corr-3*np.eye(128)).max(1),[0,.1,.5,.9,1]))
print('metric eigenvalues top 32',np.sort(eig)[::-1][:32])
for degree,weight in [(0,1/(2*np.pi)),(1,.25),(2,1/(4*np.pi)),(4,1/(48*np.pi)),(6,1/(160*np.pi))]:
    en=np.sum(G*Co**degree)*weight
    print('weight tensor degree',degree,'weighted squared norm',en)
P=F@V
sv=np.linalg.svd(P,compute_uv=False)
print('linear joint product energy ranks',[(k,float(np.sum(sv[:k]**2)/np.sum(sv**2))) for k in [7,10,12,14,20,28]])
print('linear joint product sv',sv[:35])
# Inspect source weight offset consistency, not activations.
U=A/gam[:,None]
offset=(D['b']-beta)/gam
print('centered folded offset',np.quantile(offset,[0,.1,.5,.9,1]))
print('candidate embedding condition number',eig.max()/eig.min())
np.savez('/work/tensor_source.npz',V=V,F=F,E=E,Corr=Corr,
         A=A,b=D['b'],fb=D['fb'],gamma=gam,beta=beta)
