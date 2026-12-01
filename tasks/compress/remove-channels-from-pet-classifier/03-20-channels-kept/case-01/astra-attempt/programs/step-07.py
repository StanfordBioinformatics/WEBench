# WHY: Expand convolution weights over the eight vertical positions and construct a pooling-aware weight metric.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
import numpy as np
P=np.load('/work/tensor_geometry.npz')
S=np.load('/work/folded.npz')
G=np.load('/work/geometry.npz')
A=S['A'].reshape(128,128,7)
sig=P['sig6']
B=A/sig[:,None,None]
# Channel covariance geometry is derived solely from layer-5 weights and BN parameters.
channel=.75*P['C5']+.25*np.diag(G['var5'])
rho=.35
spatial=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
ev,E=np.linalg.eigh(channel)
Ls=E*np.sqrt(np.maximum(ev,0))[None,:]
ev,E=np.linalg.eigh(spatial)
Lv=E*np.sqrt(np.maximum(ev,0))[None,:]
T=np.zeros((8,128,128,8))
Traw=np.zeros_like(T)
for p in range(8):
    for t in range(7):
        r=p+t-3
        if 0<=r<8:
            T[p,:,:,r]=B[:,:,t]
            Traw[p,:,:,r]=A[:,:,t]
Z=np.einsum('picr,cd,rs->pids',T,Ls,Lv,optimize=True).reshape(8*128,8*128)
Rfull=Z@Z.T
R=Rfull.reshape(8,128,8,128).transpose(0,2,1,3)
# A weight-derived channel-mean direction specifies only the padding-induced mean pattern.
meanpat=np.einsum('picr,c->pi',Traw,G['mu5'],optimize=True)/sig[None,:]
delta=meanpat-meanpat.mean(axis=0,keepdims=True)
mean_energy=np.mean(delta**2,axis=0)
print('padding mean-pattern squared norm per channel',np.percentile(mean_energy,[0,25,50,75,100]))
# Keep a positive stochastic component if the Gaussian BN5 prior is inconsistent at an extreme channel.
scale_delta=np.minimum(1,np.sqrt(.8/np.maximum(mean_energy,1e-12)))
delta*=scale_delta[None,:]
mean_energy=np.mean(delta**2,axis=0)
diag=np.mean(np.array([np.diag(R[p,p]) for p in range(8)]),axis=0)
sc=np.sqrt((1-mean_energy)/diag)
R*=sc[None,None,:,None]*sc[None,None,None,:]
Rbase=sum(R[p,p] for p in range(8))/8+delta.T@delta/8
print('total variance consistency max error',np.max(np.abs(np.diag(Rbase)-1)))
print('within-position standard deviation percentiles',
      np.percentile(np.sqrt(np.array([np.diag(R[p,p]) for p in range(8)])),[0,25,50,75,100]))
print('mean-pattern extrema',delta.min(),delta.max())
print('base geometry eigenvalues',np.round(np.linalg.eigvalsh(Rbase)[-20:][::-1],3))
# Horizontal pooling weights use a fixed separable spatial-correlation prior.
rho_h=.5
lags=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
hn=np.array([np.mean(rho_h**(n*lags)) for n in range(13)])
hn/=hn[1]
np.savez('/work/spatial_geometry.npz',R=R,delta=delta,Rbase=Rbase,hn=hn,
         channel=channel,rho=rho,rho_h=rho_h)
print('relative horizontal pooling factors',np.round(hn[1:],4))
