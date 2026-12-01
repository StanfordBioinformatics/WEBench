# WHY: Quantify uncertainty in the sensor parameters using only the supplied mean/covariance and stated bounds.
# The Gaussian moment model and uniform bounded parameter priors are explicit modeling assumptions.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import logsumexp
import time
D=np.load("/work/moment_model.npz")
C,S,K,mu,m=[D[k] for k in ["C","S","K","mu","m"]]
limits=D["limits"]; qmap=D["qmap"]; n=16
rng=np.random.default_rng(41827)
ii=np.arange(6)*2; jj=ii+1
def matrix(q, inverse=True):
    theta=q[:,:6]; lg=q[:,6:12]
    if inverse: theta=-theta; lg=-lg
    c=np.cos(theta)*np.exp(lg); sn=np.sin(theta)*np.exp(lg)
    T=np.zeros((q.shape[0],12,12))
    T[:,ii,ii]=c;T[:,jj,jj]=c
    T[:,ii,jj]=-sn;T[:,jj,ii]=sn
    return T
def potential(q):
    T=matrix(q);v=m[None,:]-q[:,12:]
    u=np.einsum("bij,bj->bi",T,v)-mu
    Ku=u@K
    TS=T@S; Q=TS@T.transpose(0,2,1)
    val=2*n*q[:,6:12].sum(1)+.5*((n-1)*np.einsum("ij,bij->b",K,Q)+n*np.sum(u*Ku,1))
    G=(n-1)*(K@TS)+n*Ku[:,:,None]*v[:,None,:]
    grad=np.empty_like(q)
    # dT/dtheta=-J T for each two-coordinate block.
    grad[:,:6]=(G[:,ii,ii]*T[:,jj,ii]+G[:,ii,jj]*T[:,jj,jj]
               -G[:,jj,ii]*T[:,ii,ii]-G[:,jj,jj]*T[:,ii,jj])
    grad[:,6:12]=2*n-(G[:,ii,ii]*T[:,ii,ii]+G[:,ii,jj]*T[:,ii,jj]
                     +G[:,jj,ii]*T[:,jj,ii]+G[:,jj,jj]*T[:,jj,jj])
    grad[:,12:]=-n*np.einsum("bji,bj->bi",T,Ku)
    return val,grad
def reflect(r,p,bounds):
    # Fold arbitrary displacements into [-bounds,bounds], reversing velocity on odd reflections.
    a=np.mod(r+bounds,4*bounds)
    sgn=np.where(a<2*bounds,1.,-1.)
    return np.where(a<2*bounds,a-bounds,3*bounds-a),p*sgn
A0=matrix(qmap[None,:],False)[0]
sd=np.sqrt(np.diag(A0@C@A0.T)/n)
scale=np.r_[np.full(6,.17),np.full(6,.13),sd]
bounds=limits/scale
chains=16
q=np.tile(qmap,(chains,1))+rng.normal(size=(chains,24))*scale*.15
r,_=reflect(q/scale,np.ones_like(q),bounds)
q=r*scale
U,grad=potential(q)
eps=.13
warm=1800; keep=7000
out=np.empty((keep,chains,24))
accept=0; trials=0; global_acc=0; global_trials=0
start=time.time()
for it in range(warm+keep):
    r=q/scale
    p0=rng.normal(size=q.shape); p=p0.copy()
    rr=r.copy(); gg=grad*scale
    step=eps*rng.uniform(.85,1.15)
    steps=int(rng.integers(12,23))
    p-=.5*step*gg
    for k in range(steps):
        rr+=step*p
        rr,p=reflect(rr,p,bounds)
        un,gn=potential(rr*scale)
        if k+1<steps:p-=step*gn*scale
    p-=.5*step*gn*scale
    dH=U+.5*np.sum(p0*p0,1)-un-.5*np.sum(p*p,1)
    take=np.log(rng.random(chains))<dH
    q[take]=(rr*scale)[take]; U[take]=un[take]; grad[take]=gn[take]
    accept+=take.sum(); trials+=chains
    # A reversible global angular proposal, holding the modeled new-sensor mean fixed.
    if it%3==0:
        b=int(rng.integers(6)); prop=q.copy()
        prop[:,b]=rng.uniform(-limits[b],limits[b],chains)
        ao=matrix(q,False); an=matrix(prop,False)
        prop[:,12:]+=np.einsum("bij,j->bi",ao-an,mu)
        valid=np.all(np.abs(prop)<=limits,axis=1)
        up,gp=potential(prop)
        take=valid & (np.log(rng.random(chains))<U-up)
        q[take]=prop[take]; U[take]=up[take]; grad[take]=gp[take]
        global_acc+=take.sum();global_trials+=chains
    if it>=warm:out[it-warm]=q
    if (it+1)%2000==0:
        print("iteration",it+1,"HMC acceptance",accept/trials,"seconds",time.time()-start,flush=True)
flat=out.reshape(-1,24)
# Split-chain diagnostic.
half=keep//2
spl=np.concatenate([out[:half],out[half:2*half]],axis=1)
within=spl.var(axis=0,ddof=1).mean(axis=0)
between=half*spl.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((half-1)/half*within+between/half)/within)
np.savez("/work/sensor_posterior.npz",samples=flat,chain_samples=out,scale=scale,rhat=rhat)
np.set_printoptions(precision=5,suppress=True)
print("HMC acceptance",accept/trials,"global acceptance",global_acc/global_trials)
print("Rhat max",rhat.max(),"Rhat",rhat)
print("theta mean degrees",flat[:,:6].mean(0)*180/np.pi)
print("theta sd degrees",flat[:,:6].std(0)*180/np.pi)
print("gain mean",np.exp(flat[:,6:12]).mean(0))
print("gain sd",np.exp(flat[:,6:12]).std(0))
beta=flat[:,12:].mean(0);b=np.empty(12);b[D["order"]]=beta
bsd=np.empty(12);bsd[D["order"]]=flat[:,12:].std(0)
print("beta mean",b);print("beta sd",bsd)
print("theta0 negative probability",np.mean(flat[:,0]<0))
print("theta4 negative probability",np.mean(flat[:,4]<0))
print("total seconds",time.time()-start)
'''
Path("/work/moment_posterior.py").write_text(code)
exec(compile(code,"/work/moment_posterior.py","exec"))
