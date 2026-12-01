# WHY: Integrate a bounded statistical calibration posterior, not classifier behavior, to quantify uncertainty from eight readings.
import numpy as np
import sys, time
from pathlib import Path
sys.path.insert(0,"/work")
import calibration_model as cm

code = r'''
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
'''
Path("/work/posterior_sampler.py").write_text(code)
import posterior_sampler as ps
q=np.load("/work/moment_mle.npz")["q"]
f,g=ps.batch(q)
f0,g0=cm.objective(q)
print("batch vs scalar nll",f[0]-f0,"gradient maximum difference",np.max(abs(g[0]-g0)))
for j in [0,5,6,11,12,23]:
    dq=np.zeros(24);dq[j]=1e-6
    fd=(cm.objective(q+dq,False)-cm.objective(q-dq,False))/(2e-6)
    print("gradient check",j,g[0,j],fd)
rng=np.random.default_rng(512705)
K=48
qs=np.clip(q+rng.normal(size=(K,24))*ps.scale*.7,cm.lo+1e-6,cm.hi-1e-6)
qs[:6,0]=np.linspace(1.15,1.39,6)
u=qs/ps.scale
f,g=ps.batch(qs);gu=g*ps.scale
t0=time.time()
ac=0
for it in range(1000):
    u,f,gu,a=ps.hmc(u,f,gu,rng,step=.15,L=int(rng.integers(10,27)))
    ac+=a.mean()
    if it%5==0:
        u,f,gu,_=ps.broad_move(u,f,gu,rng)
print("warmup elapsed",time.time()-t0,"acceptance",ac/1000)
print("chain nll range",f.min(),f.max())
print("chain theta mean deg",np.mean(u[:,:6]*ps.scale[:6],axis=0)*180/np.pi)
np.savez("/work/sampler_state.npz",u=u,f=f,gu=gu)
