# WHY: Build spatially pooled parameter-tensor geometry from convolution weights, padding,
# and stored BN parameters. No network is evaluated on any specific input.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz"); G=np.load("/work/geometry.npz")
w=S["conv6_w"].astype(float)[:,:,:,0]
std=np.sqrt(S["bn6_var"].astype(float)+1e-5)
v=w/std[:,None,None]
# H[p,i,c,r] is the convolution's coefficient tensor, not an activation.
H=np.zeros((8,128,128,8))
for p in range(8):
    for r in range(8):
        k=r-p+3
        if 0<=k<7:H[p,:,:,r]=v[:,:,k]
# Match a stationary channel-mean parameter vector to stored BN mean constraints,
# regularized toward the scalar BN5 parameter approximation.
m0=G["mean5"]
meanop=H.sum(3).mean(0)
target=(S["bn6_mean"]-S["conv6_b"])/std
priorerr=meanop@m0-target
print("BN mean constraint prior residual RMS",np.sqrt(np.mean(priorerr**2)))
lam=.1
ls=lsq_linear(np.r_[meanop,np.sqrt(lam)*np.diag(1/m0)],
              np.r_[target,np.sqrt(lam)*np.ones(128)],
              bounds=(np.zeros(128),np.full(128,2.)),tol=1e-12)
mu=ls.x
print("BN mean constraint adjusted residual RMS",np.sqrt(np.mean((meanop@mu-target)**2)))
print("mean parameter relative adjustments",np.quantile(mu/m0,[0,.1,.5,.9,1]))
offset=np.einsum("picr,c->pi",H,mu)
offset-=offset.mean(0,keepdims=True)
print("spatial mean-offset norm/range",np.linalg.norm(offset),offset.min(),offset.max())
# Two PSD geometries: channel-isotropic, and the previously derived upstream geometry.
eye=np.eye(128)
Rraw=np.einsum("picr,qjcr->piqj",H,H,optimize=True)
dist=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
mix=G["metric_mix"]; labels=G["metric_labels"]
Rup=np.zeros_like(Rraw)
for coef,(label,decay) in zip(mix,labels):
    if coef<1e-10:continue
    cc=np.diag(G["var5"]) if label=="diag" else G["Crect"]
    ss=float(decay)**dist
    Rup+=coef*np.einsum("picr,cd,rs,qjds->piqj",H,cc,ss,H,optimize=True)
def norm_geometry(r):
    d=np.array([np.diag(r[p,:,p,:]) for p in range(8)])
    scale=1/np.sqrt(d.mean(0))
    return r*scale[None,:,None,None]*scale[None,None,None,:]
Rraw=norm_geometry(Rraw); Rup=norm_geometry(Rup)
Rp=.2*Rraw+.8*Rup
sig=np.sqrt(np.array([np.diag(Rp[p,:,p,:]) for p in range(8)]))
print("position scale ranges",[(p,float(sig[p].min()),float(sig[p].max())) for p in range(8)])
print("pooled linear geometric ratio",np.trace(Rp.sum((0,2)))/64/128)
np.savez("/work/spatial_geometry.npz",R=Rp,offset=offset,mean5=mu,source_sig=sig)
