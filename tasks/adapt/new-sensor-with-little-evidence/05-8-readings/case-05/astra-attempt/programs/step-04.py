# WHY: Account for all source cross-covariances in the bounded moment-based
# sensor model. Samples below are sensor parameters, not network inputs.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp

D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
G=np.load("/work/pair_posterior.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]
pairs=D["planes"].astype(int)
N=524288
rng=np.random.default_rng(714298)
params=np.empty((N,24))
Q=np.linalg.inv(C)
Qblock=np.zeros((12,12))
theta,ell=G["theta"],G["ell"]
for b,p in enumerate(pairs):
    pr=G[f"prob{b}"].ravel()
    indices=np.searchsorted(np.cumsum(pr),rng.random(N))
    t=theta[indices//len(ell)]
    e=ell[indices%len(ell)]
    params[:,b]=t
    params[:,6+b]=e
    cs,sn,gg=np.cos(t),np.sin(t),np.exp(e)
    A=np.empty((N,2,2))
    A[:,0,0]=A[:,1,1]=gg*cs
    A[:,1,0]=gg*sn
    A[:,0,1]=-gg*sn
    cp=C[np.ix_(p,p)]
    Qblock[np.ix_(p,p)]=np.linalg.inv(cp)
    V=(A@cp@A.swapaxes(1,2))/8
    d=m[p]-A@mu[p]
    sd0=np.sqrt(V[:,0,0])
    slope=V[:,1,0]/sd0
    sd1=np.sqrt(V[:,1,1]-V[:,1,0]**2/V[:,0,0])
    Flo=ndtr((-1.5-d[:,0])/sd0)
    Fhi=ndtr((1.5-d[:,0])/sd0)
    beta=np.empty((N,2))
    pending=np.arange(N)
    rounds=0
    while len(pending):
        j=pending
        u=Flo[j]+rng.random(len(j))*(Fhi[j]-Flo[j])
        z0=ndtri(np.clip(u,1e-15,1-1e-15))
        cm=d[j,1]+slope[j]*z0
        low=ndtr((-1.5-cm)/sd1[j])
        high=ndtr((1.5-cm)/sd1[j])
        keep=rng.random(len(j)) < (high-low)
        kept=j[keep]
        beta[kept,0]=d[kept,0]+sd0[kept]*z0[keep]
        uz=low[keep]+rng.random(len(kept))*(high[keep]-low[keep])
        beta[kept,1]=cm[keep]+sd1[kept]*ndtri(np.clip(uz,1e-15,1-1e-15))
        pending=j[~keep]
        rounds+=1
        if rounds>100000:
            raise RuntimeError("truncation sampler did not finish")
    params[:,12+p]=beta
    print("pair",b,"truncated-normal sampling rounds",rounds)

deltaQ=Q-Qblock
logw=np.empty(N)
for start in range(0,N,4096):
    stop=min(start+4096,N)
    v=params[start:stop]
    B=np.zeros((len(v),12,12))
    for b,(i,j) in enumerate(pairs):
        c=np.cos(v[:,b])*np.exp(-v[:,6+b])
        s=np.sin(v[:,b])*np.exp(-v[:,6+b])
        B[:,i,i]=B[:,j,j]=c
        B[:,i,j]=s
        B[:,j,i]=-s
    cov=B@S@B.swapaxes(1,2)
    r=np.einsum("nij,nj->ni",B,m-v[:,12:])-mu
    logw[start:stop]=-4*(np.einsum("ij,nji->n",deltaQ,cov)+
                          np.einsum("ni,ij,nj->n",r,deltaQ,r))
w=np.exp(logw-logsumexp(logw))
ess=1/np.dot(w,w)
mean=w@params
sd=np.sqrt(w@(params*params)-mean*mean)
print("importance ESS",ess,"of",N,"largest normalized weight",w.max())
print("joint posterior angle means",mean[:6],"sd",sd[:6])
print("joint posterior log-gain means",mean[6:12],"sd",sd[6:12])
print("joint posterior beta means",mean[12:],"sd",sd[12:])
np.save("/work/sensor_parameters.npy",params)
np.save("/work/sensor_weights.npy",w)
np.savez("/work/sensor_posterior_summary.npz",mean=mean,sd=sd,ESS=ess)
