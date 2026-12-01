# WHY: Sample the bounded moment-based calibration posterior and correct for the full source covariance.
import numpy as np
from scipy.special import ndtr, ndtri
q=np.load("/work/calibration_stats.npz")
grid=np.load("/work/block_posterior_grids.npz")
C,S,m,mu,planes=[q[k] for k in ["C","S","m","mu","planes"]]
planes=planes.astype(int); n=int(q["n"])
rng=np.random.default_rng(86731)
N=400000
theta=np.empty((N,6)); logg=np.empty((N,6)); beta=np.empty((N,12))
Cblock=np.zeros_like(C)
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]
    Cblock[np.ix_(ij,ij)]=cb
    ind=rng.choice(len(grid["theta"]),N,p=grid[f"w{b}"])
    t=grid["theta"][ind]; l=grid["logg"][ind]
    theta[:,b]=t; logg[:,b]=l
    c,s=np.cos(t),np.sin(t)
    R=np.stack([c,-s,s,c],axis=-1).reshape(-1,2,2)
    A=np.exp(l)[:,None,None]*R
    V=(A@cb@np.swapaxes(A,1,2))/n
    center=m[ij]-np.einsum("nij,j->ni",A,mu[ij])
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2))
    lower=ndtr((-1.5-center)/sd)
    upper=ndtr((1.5-center)/sd)
    # Propose the coordinate with the smaller marginal truncation probability first.
    first=np.argmin(upper-lower,axis=1)
    second=1-first
    rows=np.arange(N)
    cen1=center[rows,first]; cen2=center[rows,second]
    sd1=sd[rows,first]
    ratio=V[rows,second,first]/sd1**2
    sd2=np.sqrt(V[rows,second,second]-V[rows,second,first]**2/sd1**2)
    lo1=lower[rows,first]; hi1=upper[rows,first]
    result=np.empty((N,2))
    remaining=np.arange(N)
    trials=0
    while len(remaining):
        j=remaining
        u=lo1[j]+rng.random(len(j))*(hi1[j]-lo1[j])
        v1=cen1[j]+sd1[j]*ndtri(np.clip(u,1e-15,1-1e-15))
        cm=cen2[j]+ratio[j]*(v1-cen1[j])
        p0=ndtr((-1.5-cm)/sd2[j]); p1=ndtr((1.5-cm)/sd2[j])
        accept=rng.random(len(j))<(p1-p0)
        a=j[accept]
        result[a,first[a]]=v1[accept]
        u2=p0[accept]+rng.random(len(a))*(p1[accept]-p0[accept])
        result[a,second[a]]=cm[accept]+sd2[a]*ndtri(np.clip(u2,1e-15,1-1e-15))
        remaining=j[~accept]
        trials+=1
        if trials>200000:
            raise RuntimeError("Unexpectedly inefficient truncation sampler")
    beta[:,ij]=result
    print("pair",b,"truncation iterations",trials)
H=np.linalg.inv(C)-np.linalg.inv(Cblock)
logw=np.empty(N)
for start in range(0,N,10000):
    end=min(start+10000,N); size=end-start
    L=np.zeros((size,12,12))
    for b,(i,j) in enumerate(planes):
        t=theta[start:end,b]; l=logg[start:end,b]
        c=np.cos(t)*np.exp(-l); s=np.sin(t)*np.exp(-l)
        L[:,i,i]=c; L[:,i,j]=s; L[:,j,i]=-s; L[:,j,j]=c
    r=np.einsum("nij,nj->ni",L,m-beta[start:end])-mu
    V=L@S@np.swapaxes(L,1,2)
    logw[start:end]=-.5*n*(np.einsum("ij,nji->n",H,V)+np.einsum("ni,ij,nj->n",r,H,r))
w=np.exp(logw-logw.max()); w/=w.sum()
print("importance ESS:",1/(w@w),"of",N,"max weight:",w.max())
for b,ij in enumerate(planes):
    vals=np.column_stack([np.degrees(theta[:,b]),logg[:,b],beta[:,ij]])
    avg=w@vals; sd=np.sqrt(w@((vals-avg)**2))
    print("pair",b,"[angle(deg), log gain, beta_i, beta_j]")
    print(" mean",avg,"sd",sd)
np.savez("/work/calibration_posterior.npz",theta=theta,logg=logg,beta=beta,w=w,logw=logw)
