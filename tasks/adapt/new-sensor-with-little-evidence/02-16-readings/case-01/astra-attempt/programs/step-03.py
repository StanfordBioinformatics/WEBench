# WHY: Infer the bounded sensor transformation from supplied mean/covariance statistics.
# Gaussian likelihood is a maximum-entropy modeling assumption; no network is evaluated or fitted.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m,n=M["C"],M["S"],M["m"],int(M["n"])
mu=D["mu"]; pairs=D["planes"].astype(int)
rng=np.random.default_rng(928374)
N=300000
nt,ng,nq=401,121,80
tlim=4*np.pi/9
tg=-tlim+(np.arange(nt)+.5)*(2*tlim/nt)
lg=-.4+(np.arange(ng)+.5)*(.8/ng)
tt,ll=np.meshgrid(tg,lg,indexing="ij")
tt,ll=tt.ravel(),ll.ravel()
gg=np.exp(ll)
rot=np.empty((len(tt),2,2))
rot[:,0,0]=rot[:,1,1]=np.cos(tt)
rot[:,1,0]=np.sin(tt); rot[:,0,1]=-np.sin(tt)
As=rot*gg[:,None,None]
Bs=rot.transpose(0,2,1)/gg[:,None,None]
qn,qw=leggauss(nq); qn*=1.5; qw*=1.5
angles=np.zeros((N,6)); logs=np.zeros((N,6)); beta=np.zeros((N,12))
blockC=np.zeros_like(C)
def normprob(a,b):
    return np.where(a>0, ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))
def truncdraw(a,b,u):
    pos=a>0
    v=np.empty_like(a)
    q=ndtr(-b[pos])+u[pos]*(ndtr(-a[pos])-ndtr(-b[pos]))
    v[pos]=-ndtri(np.clip(q,1e-300,1-1e-16))
    q=ndtr(a[~pos])+u[~pos]*(ndtr(b[~pos])-ndtr(a[~pos]))
    v[~pos]=ndtri(np.clip(q,1e-300,1-1e-16))
    return v
for k,p in enumerate(pairs):
    ix=np.ix_(p,p); cb=C[ix]; sb=S[ix]; blockC[ix]=cb
    ca=(As@cb)@As.transpose(0,2,1)
    iv=(Bs.transpose(0,2,1)@np.linalg.inv(cb))@Bs
    trace=np.einsum("nij,ij->n",iv,sb)
    b0=m[p][None,:]-np.einsum("nij,j->ni",As,mu[p])
    v=ca/n
    sd1=np.sqrt(v[:,0,0]); slope=v[:,1,0]/v[:,0,0]
    sd2=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    cm=b0[:,1,None]+slope[:,None]*(qn[None,:]-b0[:,0,None])
    aa=(-1.5-cm)/sd2[:,None]; bb=(1.5-cm)/sd2[:,None]
    masses=(qw[None,:]/(np.sqrt(2*np.pi)*sd1[:,None]) *
            np.exp(-.5*((qn[None,:]-b0[:,0,None])/sd1[:,None])**2) *
            normprob(aa,bb))
    prob=masses.sum(axis=1)
    logp=-2*(n-1)*ll-.5*(n-1)*trace+np.log(np.maximum(prob,1e-300))
    weights=np.exp(logp-logsumexp(logp))
    choices=rng.choice(len(tt),size=N,p=weights)
    angles[:,k]=tt[choices]; logs[:,k]=ll[choices]
    cdf=np.cumsum(masses/np.maximum(prob[:,None],1e-300),axis=1)
    # Chunked inverse discrete CDF avoids a large temporary.
    sel=np.empty(N,dtype=int)
    for start in range(0,N,10000):
        stop=min(N,start+10000)
        u=rng.random(stop-start)
        sel[start:stop]=(cdf[choices[start:stop]]<u[:,None]).sum(axis=1).clip(max=nq-1)
    beta[:,p[0]]=qn[sel]
    cm2=b0[choices,1]+slope[choices]*(beta[:,p[0]]-b0[choices,0])
    a=(-1.5-cm2)/sd2[choices]; b=(1.5-cm2)/sd2[choices]
    beta[:,p[1]]=cm2+sd2[choices]*truncdraw(a,b,rng.random(N))
    print("Independent-pair posterior",k,
          "angle deg mean/sd",np.rad2deg([np.mean(angles[:,k]),np.std(angles[:,k])]),
          "gain mean/sd",[np.mean(np.exp(logs[:,k])),np.std(np.exp(logs[:,k]))])

# Restore the full known source covariance by importance weighting.
precision_delta=np.linalg.inv(C)-np.linalg.inv(blockC)
logweight=np.empty(N)
for start in range(0,N,10000):
    end=min(start+10000,N); nn=end-start
    B=np.zeros((nn,12,12))
    for k,(i,j) in enumerate(pairs):
        a=angles[start:end,k]; invg=np.exp(-logs[start:end,k])
        c,s=np.cos(a)*invg,np.sin(a)*invg
        B[:,i,i]=B[:,j,j]=c
        B[:,i,j]=s; B[:,j,i]=-s
    transformed_S=(B@S)@B.transpose(0,2,1)
    r=np.einsum("nij,nj->ni",B,m-beta[start:end])-mu
    logweight[start:end]=-.5*((n-1)*np.einsum("nij,ij->n",transformed_S,precision_delta)
                              +n*np.einsum("ni,ij,nj->n",r,precision_delta,r))
w=np.exp(logweight-logsumexp(logweight))
np.savez("/work/transform_posterior.npz", angles=angles, logs=logs, beta=beta, weights=w)
print("Full-covariance importance ESS:",1/np.sum(w*w),"of",N)
def quantile(v,quantiles):
    ix=np.argsort(v); cw=np.cumsum(w[ix])
    return np.interp(quantiles,cw,v[ix])
for k,p in enumerate(pairs):
    print("Full posterior pair",k,
          "angle mean/10,50,90% deg",
          np.rad2deg(np.r_[w@angles[:,k],quantile(angles[:,k],[.1,.5,.9])]),
          "gain mean/10,50,90%",
          np.r_[w@np.exp(logs[:,k]),quantile(np.exp(logs[:,k]),[.1,.5,.9])])
print("Posterior beta mean:",w@beta)
print("Posterior beta sd:",np.sqrt(w@(beta*beta)-(w@beta)**2))
