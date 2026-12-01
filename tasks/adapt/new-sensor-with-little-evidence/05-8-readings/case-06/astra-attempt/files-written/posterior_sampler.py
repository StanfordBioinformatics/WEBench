
import numpy as np
from calibration_model import C,S,m,mu,P,pairs,H,n,limit,lo,hi
scale=np.r_[np.full(6,.22),np.full(6,.16),np.full(12,.55)]
ulo,uhi=lo/scale,hi/scale
def batch(q):
    q=np.atleast_2d(q)
    K=len(q)
    B=np.zeros((K,12,12))
    c=np.cos(q[:,:6])*np.exp(-q[:,6:12])
    s=np.sin(q[:,:6])*np.exp(-q[:,6:12])
    ii,jj=pairs[:,0],pairs[:,1]
    B[:,ii,ii]=c; B[:,jj,jj]=c
    B[:,ii,jj]=s; B[:,jj,ii]=-s
    v=m-q[:,12:]
    r=np.einsum("kij,kj->ki",B,v)-mu
    Hr=r@H
    HB=H@B
    BS=B@S
    f=2*n*q[:,6:12].sum(1)+n/2*(np.sum(HB*BS,axis=(1,2))+np.sum(r*Hr,axis=1))
    G=n*(HB@S+Hr[:,:,None]*v[:,None,:])
    g=np.zeros_like(q)
    g[:,:6]=-s*G[:,ii,ii]+c*G[:,ii,jj]-c*G[:,jj,ii]-s*G[:,jj,jj]
    g[:,6:12]=2*n-c*G[:,ii,ii]-s*G[:,ii,jj]+s*G[:,jj,ii]-c*G[:,jj,jj]
    g[:,12:]=-n*np.einsum("kij,ki->kj",B,Hr)
    return f,g
def hmc(u, f, gu, rng, step=.16, L=16):
    p0=rng.normal(size=u.shape)
    p=p0-.5*step*gu
    u1=u.copy()
    for t in range(L):
        u1+=step*p
        z=np.mod(u1-ulo,2*(uhi-ulo))
        flip=z>(uhi-ulo)
        u1=ulo+np.where(flip,2*(uhi-ulo)-z,z)
        p=np.where(flip,-p,p)
        f1,g1=batch(u1*scale)
        gu1=g1*scale
        p-=(.5 if t==L-1 else 1.)*step*gu1
    delta=f-f1+.5*np.sum(p0*p0-p*p,axis=1)
    accept=np.log(rng.random(len(u)))<delta
    u=np.where(accept[:,None],u1,u)
    f=np.where(accept,f1,f)
    gu=np.where(accept[:,None],gu1,gu)
    return u,f,gu,accept
def broad_move(u,f,gu,rng):
    q=u*scale
    proposal=q.copy()
    rows=np.arange(len(q))
    ix=rng.integers(0,6,len(q))
    proposal[rows,ix]=-q[rows,ix]
    fp,gp=batch(proposal)
    acc=np.log(rng.random(len(q)))<f-fp
    u=np.where(acc[:,None],proposal/scale,u)
    f=np.where(acc,fp,f)
    gu=np.where(acc[:,None],gp*scale,gu)
    return u,f,gu,acc
