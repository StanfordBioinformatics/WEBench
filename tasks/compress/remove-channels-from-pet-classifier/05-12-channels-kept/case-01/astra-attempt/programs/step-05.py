# WHY: Build shifted-filter Gram matrices for the actual 8-row padded convolution
# and derive scalar pooling weights from conv5 filter autocorrelations.
# All quantities come from weights and stored BN statistics; no network is run.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/folded.npz"); M=np.load("/work/weight_metric.npz")
F=D["F"]; H=M["H"]; gam=M["gamma"]
K5=M["K5"]; var5=M["var5"]; mu5=M["mu5"]
idx7=np.arange(7); idx8=np.arange(8)
mask=((idx8[:,None]+idx7[None,:]-3)>=0)&((idx8[:,None]+idx7[None,:]-3)<8)
overlap=mask.T@mask.astype(float)/8.
names=[]; cov8=[]; marg=[]
for name,K in [("diagonal",np.diag(var5)),("filterGram",K5)]:
    for rho in [0.,.25,.5,.75,.9,.99,1.]:
        S7=rho**np.abs(idx7[:,None]-idx7[None,:])
        Q7=np.kron(K,S7*overlap)
        diag=np.einsum("ij,ij->i",F@Q7,F)/(gam*gam)
        S8=rho**np.abs(idx8[:,None]-idx8[None,:])
        cov8.append(np.kron(K,S8)); marg.append(diag); names.append((name,rho))
marg=np.asarray(marg).T
reg=.015
prior=np.zeros(len(names)); prior[names.index(("filterGram",.75))]=1.
coef,_=nnls(np.vstack([marg,np.sqrt(reg)*np.eye(len(names))]),
            np.r_[np.ones(128),np.sqrt(reg)*prior])
Q8=sum(c*q for c,q in zip(coef,cov8))
print("Padded metric coefficients",[(name,round(c,5)) for name,c in zip(names,coef) if c>1e-6])
print("Stored variance relative rms",np.sqrt(np.mean((marg@coef-1)**2)))
E=np.zeros((8,128,128,8))
hf=H.reshape(128,128,7)
for t in range(8):
    for r in range(7):
        s=t+r-3
        if 0<=s<8:
            E[t,:,:,s]=hf[:,:,r]
E=E.reshape(8*128,128*8)
Rbig=E@Q8@E.T
Rtu=Rbig.reshape(8,128,8,128).transpose(0,2,1,3)
Rmean=np.mean(np.array([Rtu[t,t] for t in range(8)]),axis=0)
rad=np.sqrt(np.diag(Rmean))
Rtu=Rtu/rad[None,None,:,None]/rad[None,None,None,:]
Rmean=np.mean(np.array([Rtu[t,t] for t in range(8)]),axis=0)
# BN6 centering fixes the spatial average; BN5 moments describe only the
# position-dependent shift induced by zero padding.
rawmean=np.einsum("icr,tr,c->ti",hf,mask.astype(float),mu5)
delta=rawmean-rawmean.mean(0)
print("Position-dependent centering shifts: rms/min/max",np.sqrt(np.mean(delta**2)),delta.min(),delta.max())
print("Local standard deviation range",np.sqrt(np.array([np.diag(Rtu[t,t]) for t in range(8)])).min(),
      np.sqrt(np.array([np.diag(Rtu[t,t]) for t in range(8)])).max())
# Channelwise conv5 horizontal filter autocorrelations, kernelized by a
# fixed scalar Hermite polynomial. This supplies pooling penalties, not data.
w5=np.asarray(W["conv5_w"],float).reshape(128,96,7)
norm=np.sum(w5*w5,axis=(1,2))
t5=W["bn5_beta"]/W["bn5_gamma"]
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
aut=[]
for lag in range(8):
    corr=np.sum(w5[:,:,:7-lag]*w5[:,:,lag:],axis=(1,2))/norm if lag<7 else np.zeros(128)
    cv=np.zeros(128)
    for p in range(1,33):
        al=ndtr(t5) if p==1 else phi*eval_hermitenorm(p-2,-t5)/np.sqrt(factorial(p))
        cv+=(W["bn5_gamma"]*al)**2*corr**p
    aut.append(1. if lag==0 else np.mean(cv/var5))
aut=np.clip(np.array(aut),0,1)
pweights=np.array([(8+2*np.sum((8-np.arange(1,8))*aut[1:]**p))/64 for p in range(1,9)])
pweights/=pweights[0]
print("Horizontal weight autocorrelation",aut)
print("Relative tensor pooling weights",pweights)
print("Pooled/local linear Gram trace ratio",np.trace(Rtu.mean((0,1)))/np.trace(Rmean))
np.savez("/work/pooled_geometry.npz",Rtu=Rtu,R=Rmean,delta=delta,pweights=pweights,coef=coef,
         rad=rad,Q8=Q8)
