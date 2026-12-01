# WHY: Build a BN-scaled, spatially weighted Gram metric entirely from convolution weights.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize_scalar
S=np.load('/work/source_arrays.npz')
Q=S['conv6_w'].astype(float).reshape(128,128,7)/np.sqrt(S['bn6_var'].astype(float)[:,None,None]+1e-5)
V5=S['conv5_w'].astype(float).reshape(128,96,7)
g5=S['bn5_gamma'].astype(float)
t5=S['bn5_beta'].astype(float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
coeff=[]
for n in range(1,13):
    a=ndtr(t5) if n==1 else phi*eval_hermitenorm(n-2,-t5)/np.sqrt(factorial(n))
    coeff.append(g5*a)
coeff=np.asarray(coeff)
off=np.arange(7)-3
cover=np.array([[sum(0<=r+h<8 and 0<=r+t<8 for r in range(8))/8 for t in off] for h in off])
dist=np.abs(off[:,None]-off[None,:])
def conv5gram(rho,dx=0):
    R=rho**np.abs(off[:,None]-off[None,:]-dx)
    return np.einsum('ich,ht,jct->ij',V5,R,V5,optimize=True)
def make(rho):
    raw=conv5gram(rho)
    sd=np.sqrt(np.diag(raw))
    C=np.clip(raw/sd[:,None]/sd[None,:],-1,1)
    Mlist=[]
    total=np.zeros((128,128))
    for n in range(1,13):
        M=coeff[n-1,:,None]*coeff[n-1,None,:]*C**n
        Mlist.append(M)
        R=cover*rho**(n*dist)
        total+=np.einsum('ich,cd,ht,jdt->ij',Q,M,R,Q,optimize=True)
    return total,sd,Mlist
def objective(rho):
    C,_,_=make(rho)
    return np.mean(np.log(np.maximum(np.diag(C),1e-12))**2)
res=minimize_scalar(objective,bounds=(.01,.95),method='bounded',options={'xatol':2e-4})
rho=float(res.x)
Craw,sd5,_=make(rho)
sd6=np.sqrt(np.diag(Craw))
C=Craw/sd6[:,None]/sd6[None,:]
C=(C+C.T)/2
ev,U=np.linalg.eigh(C)
print('weight-statistic metric rho',rho,'objective',res.fun)
print('proxy variance quantiles before diagonal normalization',np.quantile(np.diag(Craw),[0,.1,.5,.9,1]))
print('metric smallest eigenvalue',ev.min())
print('metric energy ranks8/16/32',[np.sum(ev[-r:])/np.sum(ev) for r in [8,16,32]])
# Spatial-overlap scalar factors for each tensor order.
Qn=Q/sd6[:,None,None]
spatial=[]
for dx in range(8):
    C5x=conv5gram(rho,dx)/sd5[:,None]/sd5[None,:]
    cpq=np.zeros((8,8))
    for n in range(1,13):
        M=coeff[n-1,:,None]*coeff[n-1,None,:]*C5x**n
        E=np.einsum('ich,cd,idt->ht',Qn,M,Qn,optimize=True)/128
        for p in range(8):
            for q in range(8):
                validp=((p+off)>=0)&((p+off)<8)
                validq=((q+off)>=0)&((q+off)<8)
                R=rho**(n*np.abs(p+off[:,None]-q-off[None,:]))
                cpq[p,q]+=np.sum(E*R*validp[:,None]*validq[None,:])
    spatial.append(cpq)
spatial=np.asarray(spatial)
dxweight=np.array([8]+[2*(8-dx) for dx in range(1,8)])/64
lam=np.array([np.einsum('d,dpq->',dxweight,spatial**n)/64 for n in range(1,13)])
lam=lam/lam[0]
print('relative tensor-order weights',lam)
print('spatial Gram range',spatial.min(),spatial.max())
# Factor C=Ucoord Ucoord.T. All coordinates are derived from weights.
Ucoord=U[:,::-1]*np.sqrt(np.maximum(ev[::-1],1e-12))[None,:]
np.savez('/work/tensor_metric.npz',C=C,U=Ucoord,lambda_order=lam,rho=rho,proxy_sd=sd6,spatial=spatial)
