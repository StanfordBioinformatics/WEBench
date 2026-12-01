# WHY: Correct the pairwise moment posterior to the full source covariance by importance integration, without evaluating any network.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
D=np.load("/work/inputs.npz"); M=np.load("/work/moments.npz")
Q=np.load("/work/pair_posterior.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]
pairs=D["planes"].astype(int); n=8
Cb=np.load("/work/Cblock.npy")
Delta=np.linalg.inv(C)-np.linalg.inv(Cb)
rng=np.random.default_rng(60317)
N=400000
angles=np.empty((N,6)); logs=np.empty((N,6)); beta=np.empty((N,12))
corr=np.zeros(N)
grid=np.linspace(-1.5,1.5,321); dx=grid[1]-grid[0]
Agrid=Q["A"]
for b,ij in enumerate(pairs):
    p=Q[f"p{b}"]; q=Q[f"Q{b}"]
    pick=rng.choice(len(p),size=N,p=p)
    angles[:,b]=Q["theta"][pick]; logs[:,b]=Q["loggain"][pick]
    c=C[np.ix_(ij,ij)]
    V=np.einsum("nai,ij,nbj->nab",Agrid,c,Agrid)/n
    a=m[ij]-np.einsum("nij,j->ni",Agrid,mu[ij])
    sx=np.sqrt(V[:,0,0]); slope=V[:,1,0]/V[:,0,0]
    sy=np.sqrt(V[:,1,1]-V[:,1,0]**2/V[:,0,0])
    z=(grid[None,:]-a[:,0,None])/sx[:,None]
    cy=a[:,1,None]+slope[:,None]*(grid[None,:]-a[:,0,None])
    lo=(-1.5-cy)/sy[:,None]; hi=(1.5-cy)/sy[:,None]
    prob=np.where(lo>0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    f=np.exp(-z*z/2)/(np.sqrt(2*np.pi)*sx[:,None])*prob
    binmass=(f[:,1:]+f[:,:-1])*(dx/2)
    cdf=np.concatenate([np.zeros((len(p),1)),np.cumsum(binmass,axis=1)],axis=1)
    total=np.maximum(cdf[:,-1],1e-300)
    cdf/=total[:,None]
    for st in range(0,N,4096):
        en=min(st+4096,N); k=pick[st:en]; r=rng.random(en-st)
        j=np.sum(cdf[k]<r[:,None],axis=1)-1
        j=np.clip(j,0,len(grid)-2)
        cm=cdf[k,j+1]-cdf[k,j]
        u=(r-cdf[k,j])/cm
        x=grid[j]+dx*u
        cy0=a[k,1]+slope[k]*(x-a[k,0])
        lower=(-1.5-cy0)/sy[k]; upper=(1.5-cy0)/sy[k]
        pl=ndtr(lower); pu=ndtr(upper)
        ql=ndtr(-upper); qu=ndtr(-lower)
        prob0=np.where(lower>0,qu-ql,pu-pl)
        v=rng.random(en-st)
        val1=ndtri(np.clip(pl+v*(pu-pl),1e-300,1-1e-16))
        val2=-ndtri(np.clip(ql+v*(qu-ql),1e-300,1-1e-16))
        y=cy0+sy[k]*np.where(lower>0,val2,val1)
        beta[st:en,ij[0]]=x; beta[st:en,ij[1]]=y
        zz=(x-a[k,0])/sx[k]
        true_log=-.5*zz*zz-np.log(np.sqrt(2*np.pi)*sx[k])+np.log(np.maximum(prob0,1e-300))-np.log(q[k])
        proposal_log=np.log(cm/dx)
        corr[st:en]+=true_log-proposal_log
    print("sampled pair",b,flush=True)
lw=corr.copy()
for st in range(0,N,4096):
    en=min(st+4096,N); k=en-st
    B=np.zeros((k,12,12))
    for b,(i,j) in enumerate(pairs):
        g=np.exp(-logs[st:en,b]); t=angles[st:en,b]
        cc=g*np.cos(t); ss=g*np.sin(t)
        B[:,i,i]=cc; B[:,i,j]=ss
        B[:,j,i]=-ss; B[:,j,j]=cc
    v=np.einsum("nij,nj->ni",B,m-beta[st:en])-mu
    BSBT=B@S@B.transpose(0,2,1)
    lw[st:en]-=n/2*(np.einsum("ij,nji->n",Delta,BSBT)+np.einsum("ni,ij,nj->n",v,Delta,v))
w=np.exp(lw-logsumexp(lw))
print("ESS",1/(w@w),"largest normalized weight",w.max())
print("proposal correction mean/sd",corr.mean(),corr.std())
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    av=w@angles[:,b]; gv=w@np.exp(logs[:,b]); bv=w@beta[:,ij]
    sd=np.sqrt(w@((angles[:,b]-av)**2))
    ii=np.argsort(angles[:,b])
    qs=np.interp([.05,.5,.95],np.cumsum(w[ii]),angles[ii,b])
    print("pair",b,"angle mean/sd",av,sd,"q05/50/95",qs,
          "gain mean",gv,"beta mean",bv)
    print(" probability negative angle",w@(angles[:,b]<0))
np.savez_compressed("/work/posterior_samples.npz",angles=angles,logs=logs,beta=beta,weight=w,logweight=lw)
