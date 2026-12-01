# WHY: Construct exact vertical-padding covariance contractions and row-dependent coefficient parameters from weights.
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import minimize
D=np.load('/work/source_weights.npz')
S=np.load('/work/spatial_metric.npz')
T=np.load('/work/tensor_geometry.npz')
V=D['conv6_w'].astype(float)[...,0]
sig=np.sqrt(D['bn6_var'].astype(float)+1e-5)
P=V/sig[:,None,None]
valid=np.array([[float(0<=r+k-3<8) for k in range(7)] for r in range(8)])
posmean=np.einsum('ick,rk,c->ri',P,valid,S['mu5'])
mp=posmean-posmean.mean(0)
vmean=np.mean(mp*mp,axis=0)
print('normalized row-mean variance range',np.quantile(vmean,[0,.25,.5,.75,1]))
# Alternative channel metric is formed from a spatially correlated conv5 weight Gram.
V5=D['conv5_w'].astype(float)[:,:,0,:]
t5=D['bn5_beta']/D['bn5_gamma']
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
hs=np.array([D['bn5_gamma']*ndtr(t5)]+[
    D['bn5_gamma']*phi*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
    for m in range(2,33)])
dist=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
covs=[]
for r4,rho in [(0.,float(S['rho_y'])),(.6,.3299724965113856)]:
    if r4==0:
        C=S['C5']
    else:
        K5=np.einsum('ick,kq,jcq->ij',V5,r4**dist,V5,optimize=True)
        R5=K5/np.sqrt(np.outer(np.diag(K5),np.diag(K5)))
        C=sum(np.outer(hs[m-1],hs[m-1])*R5**m for m in range(1,33))
    cov=np.empty((8,8,128,128))
    for p in range(8):
        for q in range(p,8):
            spatial=rho**np.abs(q-p+np.arange(7)[None,:]-np.arange(7)[:,None])
            spatial*=valid[p,:,None]*valid[q,None,:]
            cov[p,q]=np.einsum('ick,cd,kq,jdq->ij',P,C,spatial,P,optimize=True)
            cov[q,p]=cov[p,q].T
    avgvar=sum(np.diag(cov[p,p]) for p in range(8))/8
    calibration=np.sqrt(np.maximum(.05,1-vmean)/avgvar)
    cov*=calibration[None,None,:,None]*calibration[None,None,None,:]
    print('geometry',r4,'BN variance calibration range',np.quantile(calibration,[0,.25,.5,.75,1]))
    print('local variance ranges',[(p,round(np.median(np.diag(cov[p,p])),3)) for p in range(8)])
    covs.append(cov)
np.savez('/work/padded_geometry.npz',cov0=covs[0],cov1=covs[1],mp=mp,Ei=T['Ei'],
         F=T['F'],H=T['H'],outweight=T['outweight'],t=T['t'],hx=T['hx'])
