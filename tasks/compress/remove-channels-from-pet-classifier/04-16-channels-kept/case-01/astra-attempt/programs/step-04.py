# WHY: Build spatially pooled weight-tensor Gram matrices; no network or input is evaluated.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, eval_hermitenorm, factorial
S=np.load('/work/source_weights.npz'); F=np.load('/work/folded.npz')
P=np.load('/work/metric_parts.npz')
A=F['A']; B=F['B']; C=F['C']; gamma=S['bn6_gamma'].astype(float)
Q=P['Q']; mask=P['mask']; offsets=np.arange(-3,4)
def var_ratio(rho):
    G=np.einsum('ijrs,rs->ij',Q,rho**np.abs(offsets[:,None]-offsets[None,:])*mask,optimize=True)
    return np.mean(np.diag(G)/gamma**2)-1
rho=brentq(var_ratio,0,.99)
K5=P['K5']
# The 64 matrices contract shifted conv6 weight tensors at each pair of output rows.
Wstd=A.reshape(128,128,7)/gamma[:,None,None]
Qstd=np.einsum('icr,cd,jds->ijrs',Wstd,K5,Wstd,optimize=True)
R=[]
for y in range(8):
    for z in range(8):
        iy=y+offsets; iz=z+offsets
        K=rho**np.abs(iy[:,None]-iz[None,:])
        K*=((iy[:,None]>=0)&(iy[:,None]<8)&(iz[None,:]>=0)&(iz[None,:]<8))
        R.append(np.einsum('ijrs,rs->ij',Qstd,K,optimize=True))
R=np.array(R)
G=sum(R[y*8+y] for y in range(8))/8
scale=np.sqrt(np.diag(G))
R/=scale[None,:,None]*scale[None,None,:]
G=sum(R[y*8+y] for y in range(8))/8
ev,V=np.linalg.eigh(G)
# A full-rank change of coordinates, not a truncation.
root=(V*np.sqrt(np.maximum(ev,1e-10)))@V.T
iroot=(V*(1/np.sqrt(np.maximum(ev,1e-10))))@V.T
cross=R@iroot
pair=np.einsum('ab,pbc,cd->pad',iroot,R,iroot,optimize=True)
Cc=C-C.mean(axis=0,keepdims=True)
CtC=Cc.T@Cc
metric=(CtC+np.diag(np.diag(CtC)))/(2*np.trace(CtC)/128)
sourceout=B*gamma[None,:]
outgram=sourceout.T@metric@sourceout
degree=6
t=S['bn6_beta'].astype(float)/gamma
phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
coeff=np.vstack([phi+t*ndtr(t),ndtr(t)]+[
    (-1)**(m-2)*eval_hermitenorm(m-2,t)*phi/np.sqrt(factorial(m))
    for m in range(2,degree+1)])
# Horizontal pooling contraction for the same separable spatial metric.
h=np.array([(8+2*sum((8-d)*rho**(d*m) for d in range(1,8)))/64 for m in range(1,degree+1)])
h/=h[0]
Kss=sum(h[m-1]*np.outer(coeff[m],coeff[m])*np.mean(R**m,axis=0) for m in range(1,degree+1))
constant=np.sum(outgram*Kss)
print('spatial metric rho',rho,'G eigenvalue range',ev[0],ev[-1])
print('horizontal degree weights',h)
print('source tensor energies by degree',[
    np.sum(outgram*(h[m-1]*np.outer(coeff[m],coeff[m])*np.mean(R**m,axis=0)))
    for m in range(1,degree+1)])
print('total tensor energy',constant)
print('mean pooled correlations',np.quantile(np.diag(np.mean(R,axis=0)),[0,.25,.5,.75,1]))
np.savez('/work/tensor_geometry.npz',R=R,G=G,root=root,iroot=iroot,cross=cross,pair=pair,
         metric=metric,sourceout=sourceout,outgram=outgram,coeff=coeff,h=h,Kss=Kss,constant=constant,rho=rho)
