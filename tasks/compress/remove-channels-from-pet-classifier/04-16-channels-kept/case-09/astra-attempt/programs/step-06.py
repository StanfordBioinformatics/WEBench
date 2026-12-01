# WHY: Build a pooled-convolution weight metric, including padding and spatial covariance inferred only from filters and BN arrays.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
D=np.load("/work/source_weights.npz")
M=np.load("/work/metric.npz")
rho=float(M["rho"]); S=M["S"]; edge=M["edge"]
Q=D["conv6_w"].reshape(128,128,7)/np.sqrt(D["bn6_var"][:,None,None]+1e-5)
off=np.arange(-3,4)
mask=((np.arange(8)[:,None]+off[None,:]>=0)&(np.arange(8)[:,None]+off[None,:]<8)).astype(float)
Gs=np.empty((8,8,128,128))
for r in range(8):
    for s in range(8):
        R=rho**np.abs((r+off)[:,None]-(s+off)[None,:])
        R*=mask[r,:,None]*mask[s,None,:]
        Gs[r,s]=np.einsum("ict,cd,tu,jdu->ij",Q,S,R,Q,optimize=True)
avgdiag=np.mean([np.diag(Gs[r,r]) for r in range(8)],axis=0)
scale=np.sqrt(avgdiag/np.maximum(1-np.mean(edge**2,axis=1),.1))
Gs/=scale[None,None,:,None]*scale[None,None,None,:]
C=np.mean([Gs[r,r] for r in range(8)],axis=0)+edge@edge.T/8
# Derive a horizontal correlation profile from conv5 kernel autocorrelations.
V=D["conv5_w"].reshape(128,96,7)
R0=rho**np.abs(off[:,None]-off[None,:])
vv=np.einsum("ict,tu,icu->i",V,R0,V,optimize=True)
t5=D["bn5_beta"]/D["bn5_gamma"]
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
cc=[]
for n in range(1,41):
    if n==1: a=ndtr(t5)
    else: a=phi*eval_hermitenorm(n-2,-t5)*np.exp(-.5*gammaln(n+1))
    cc.append((D["bn5_gamma"]*a)**2)
cc=np.asarray(cc)
importance=np.sum(Q**2,axis=(0,2))
hr=[]
for d in range(8):
    R=rho**np.abs(off[:,None]-(d+off)[None,:])
    corr=np.clip(np.einsum("ict,tu,icu->i",V,R,V,optimize=True)/vv,-1,1)
    post=(cc*corr[None,:]**np.arange(1,41)[:,None]).sum(0)
    hr.append(float(np.sum(importance*post)/np.sum(importance*cc.sum(0))))
hr=np.array(hr);hr[0]=1
h=np.array([(8+2*np.sum((8-np.arange(1,8))*hr[1:]**n))/64 for n in range(41)])
print("horizontal correlation profile",np.round(hr,4))
print("pooling factors, orders 1..8",np.round(h[1:9],4))
print("source per-row variance range",min(np.diag(Gs[r,r]).min() for r in range(8)),
      max(np.diag(Gs[r,r]).max() for r in range(8)))
print("global moment diagonal",np.diag(C).min(),np.diag(C).max())
print("C minimum eigenvalue",np.linalg.eigvalsh(C)[0])
np.savez("/work/pooled_geometry.npz",Gs=Gs,edge=edge,C=C,h=h,hr=hr,rho=rho,scale=scale)
