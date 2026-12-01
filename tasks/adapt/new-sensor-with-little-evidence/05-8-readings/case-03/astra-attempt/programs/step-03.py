# WHY: Infer sensor-parameter uncertainty from mean/covariance summaries only.
# This never evaluates a network or fits its behavior.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from numpy.polynomial.legendre import leggauss

w=np.load("/work/source_copy.npz")
st=np.load("/work/stats.npz")
C,S,m=st["C"],st["S"],st["m"]
mu=w["mu"]
planes=w["planes"].astype(int)
n=8
rng=np.random.default_rng(20260417)
N=300000

nt,ng=800,200
tv=-4*np.pi/9+(np.arange(nt)+0.5)*(8*np.pi/9)/nt
lv=-0.4+(np.arange(ng)+0.5)*0.8/ng
tt,ll=np.meshgrid(tv,lv,indexing="ij")
t,l=tt.ravel(),ll.ravel()
g=np.exp(l)
R=np.empty((len(t),2,2))
R[:,0,0]=R[:,1,1]=np.cos(t)
R[:,0,1]=-np.sin(t)
R[:,1,0]=np.sin(t)
Ag=g[:,None,None]*R
Bg=np.swapaxes(R,1,2)/g[:,None,None]
nodes,qw=leggauss(48)
nodes=1.5*nodes
qw=1.5*qw
theta=np.empty((N,6))
loggain=np.empty((N,6))
beta=np.empty((N,12))
grid_save={"theta_grid":tv,"loggain_grid":lv}

def truncated_normal(mean,sd,lo,hi):
    a=(lo-mean)/sd
    b=(hi-mean)/sd
    flip=a>0
    aa=np.where(flip,-b,a)
    bb=np.where(flip,-a,b)
    pa,pb=ndtr(aa),ndtr(bb)
    u=pa+(pb-pa)*rng.random(np.shape(mean))
    z=ndtri(np.clip(u,1e-300,1-1e-16))
    return mean+sd*np.where(flip,-z,z)

def sample_beta(d,K):
    # Start with the more strongly truncated marginal, then rejection-sample
    # the other coordinate's truncation probability.
    sd=np.sqrt(np.diagonal(K,axis1=1,axis2=2))
    Z=ndtr((1.5-d)/sd)-ndtr((-1.5-d)/sd)
    first=np.argmin(Z,axis=1)
    second=1-first
    rr=np.arange(len(d))
    d0=d[rr,first]; d1=d[rr,second]
    s0=sd[rr,first]
    cov=K[:,0,1]
    slope=cov/s0**2
    s1=np.sqrt(K[rr,second,second]-cov**2/s0**2)
    out=np.empty_like(d)
    pending=np.arange(len(d))
    iterations=0
    while len(pending):
        jj=pending
        z0=truncated_normal(d0[jj],s0[jj],-1.5,1.5)
        cm=d1[jj]+slope[jj]*(z0-d0[jj])
        prob=ndtr((1.5-cm)/s1[jj])-ndtr((-1.5-cm)/s1[jj])
        take=rng.random(len(jj))<prob
        kk=jj[take]
        out[kk,first[kk]]=z0[take]
        out[kk,second[kk]]=truncated_normal(cm[take],s1[kk],-1.5,1.5)
        pending=jj[~take]
        iterations+=1
        if iterations>10000:
            raise RuntimeError("Unexpectedly slow bounded-normal sampling")
    return out,iterations

for b,idx in enumerate(planes):
    cb=C[np.ix_(idx,idx)]
    sb=S[np.ix_(idx,idx)]
    Ki=Ag@cb@np.swapaxes(Ag,1,2)/n
    d=m[idx]-np.einsum("nij,j->ni",Ag,mu[idx])
    k00=Ki[:,0,0]; slope=Ki[:,1,0]/k00
    sd0=np.sqrt(k00)
    sd1=np.sqrt(Ki[:,1,1]-Ki[:,1,0]**2/k00)
    mass=np.zeros(len(t))
    for node,ww in zip(nodes,qw):
        cm=d[:,1]+slope*(node-d[:,0])
        density=np.exp(-.5*((node-d[:,0])/sd0)**2)/(np.sqrt(2*np.pi)*sd0)
        mass+=ww*density*(ndtr((1.5-cm)/sd1)-ndtr((-1.5-cm)/sd1))
    rotated=Bg@sb@np.swapaxes(Bg,1,2)
    trace=np.einsum("ij,nji->n",np.linalg.inv(cb),rotated)
    logp=-2*(n-1)*l-.5*n*trace+np.log(np.maximum(mass,1e-300))
    p=np.exp(logp-logsumexp(logp))
    grid_save[f"logp_{b}"]=logp.reshape(nt,ng)
    chosen=rng.choice(len(p),size=N,p=p)
    theta[:,b]=t[chosen]
    loggain[:,b]=l[chosen]
    beta[:,idx],iters=sample_beta(d[chosen],Ki[chosen])
    print("pair",b,
          "angle quantiles degrees",np.rad2deg(np.quantile(theta[:,b],[.025,.25,.5,.75,.975])),
          "gain mean/sd",np.exp(loggain[:,b]).mean(),np.exp(loggain[:,b]).std(),
          "beta mean",beta[:,idx].mean(axis=0),
          "P(angle>0)",np.mean(theta[:,b]>0),
          "sampling rounds",iters)

np.savez("/work/pair_grids.npz",**grid_save)
np.savez("/work/posterior_independent.npz",theta=theta,loggain=loggain,beta=beta)
