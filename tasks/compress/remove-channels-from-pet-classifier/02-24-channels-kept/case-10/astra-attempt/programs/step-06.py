# WHY: Build pooled, weight-derived polynomial Gram matrices for a data-free tensor factorization.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load('/work/source_weights.npz')
G=np.load('/work/spatial_metric.npz')
V=D['conv6_w'].astype(float)[...,0]
C=G['C5']
rho=float(G['rho_y'])
raw=[]
for dy in range(8):
    S=rho**np.abs(dy+np.arange(7)[None,:]-np.arange(7)[:,None])
    raw.append(np.einsum('ick,cd,kq,jdq->ij',V,C,S,V,optimize=True))
sd=np.sqrt(np.diag(raw[0]))
R=np.array([r/np.outer(sd,sd) for r in raw])
ev,Q=np.linalg.eigh(R[0])
idx=np.argsort(ev)[::-1]
ev,Q=ev[idx],Q[:,idx]
E=Q*np.sqrt(ev)[None,:]
Ei=Q/np.sqrt(ev)[None,:]  # E^{-T}
print('geometry eigenvalues',np.round(ev[:30],4),'min',ev[-1])
L=np.array([Ei.T@r@Ei for r in R])
B=np.array([r@Ei for r in R])
print('lag-operator max singular values',[round(np.linalg.svd(l,compute_uv=False)[0],5) for l in L])
# Horizontal covariance decay from the conv5 weights and analytic scalar coefficients.
V5=D['conv5_w'].astype(float)[:,:,0,:]
g5=D['bn5_gamma'].astype(float)
t5=D['bn5_beta']/g5
p5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
h5=np.array([g5*ndtr(t5)]+[
    g5*p5*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
    for m in range(2,65)])
c5=[]
for dx in range(8):
    S=rho**np.abs(dx+np.arange(7)[None,:]-np.arange(7)[:,None])
    c5.append(np.einsum('ick,kq,icq->i',V5,S,V5,optimize=True))
c5=np.array(c5)
c5/=c5[0]
post5=sum(h5[m-1][None,:]**2*c5**m for m in range(1,65))
post5/=post5[0]
rx=np.clip(np.median(post5,axis=1),0,1)
rx[0]=1.
print('horizontal correlation sequence',np.round(rx,4))
degree=20
hx=np.array([(8+2*np.sum((8-np.arange(1,8))*rx[1:]**m))/64 for m in range(1,degree+1)])
wy=np.r_[8,np.arange(7,0,-1)]/64
gamma=D['bn6_gamma'].astype(float)
t=D['bn6_beta']/gamma
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
a=np.array([ndtr(t)]+[
    phi*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
    for m in range(2,degree+1)])
F=D['fc1_w'].astype(float)*gamma[None,:]
K=np.zeros((128,128))
terms=[]
for m in range(1,degree+1):
    P=wy[0]*R[0]**m
    for dy in range(1,8):
        P+=wy[dy]*(R[dy]**m+R[dy].T**m)
    Km=hx[m-1]*np.outer(a[m-1],a[m-1])*P
    terms.append(Km)
    K+=Km
print('fc1 coefficient energy by degree',np.round([np.trace(F@k@F.T) for k in terms],5))
f2=D['fc2_w'].astype(float)
norm2=np.sum(f2*f2,axis=0)
print('fc2 column squared-norm quantiles',np.quantile(norm2,[0,.1,.5,.9,1]))
# A diagonal output metric retains a conservative per-fc1-neuron importance weighting.
outweight=np.sqrt(.5+.5*norm2/np.mean(norm2))
H=F*outweight[:,None]
print('weighted tensor energy',np.trace(H@K@H.T))
np.savez('/work/tensor_geometry.npz',R=R,E=E,Ei=Ei,L=L,B=B,hx=hx,wy=wy,
         a=a,t=t,F=F,H=H,outweight=outweight,K=K,rx=rx)
