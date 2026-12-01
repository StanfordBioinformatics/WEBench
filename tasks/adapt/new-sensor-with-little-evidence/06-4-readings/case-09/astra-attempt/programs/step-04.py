# WHY: Numerically integrate bounded sensor-parameter uncertainty using source moments and deployment mean/covariance only.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/statistics.npz")
mu,C,m,S,planes=D["mu"],D["C"],D["m"],D["S"],D["planes"]
n=int(D["n"]); N=300000
rng=np.random.default_rng(826183)
t,tw=leggauss(144); t=t*(4*np.pi/9); tw=tw*(4*np.pi/9)
l,lw=leggauss(64); l=l*.4; lw=lw*.4
bn,bw=leggauss(48); bn=1.5*bn; bw=1.5*bw
T,L=np.meshgrid(t,l,indexing="ij")
T=T.ravel(); L=L.ravel()
GW=(tw[:,None]*lw[None,:]).ravel()
G=np.exp(L); co=np.cos(T); si=np.sin(T)
AA=np.empty((len(T),2,2))
AA[:,0,0]=AA[:,1,1]=G*co
AA[:,0,1]=-G*si; AA[:,1,0]=G*si
II=np.transpose(AA,(0,2,1))/G[:,None,None]**2
theta=np.empty((N,6)); logs=np.empty((N,6)); beta=np.empty((N,12))
C0=np.zeros_like(C)

for b,ij in enumerate(planes):
    c=C[np.ix_(ij,ij)]; s=S[np.ix_(ij,ij)]
    C0[np.ix_(ij,ij)]=c
    ci=np.linalg.inv(c)
    V=np.einsum("nij,jk,nlk->nil",AA,c,AA)/n
    h=m[ij]-np.einsum("nij,j->ni",AA,mu[ij])
    sd1=np.sqrt(V[:,0,0])
    slope=V[:,1,0]/V[:,0,0]
    sd2=np.sqrt(V[:,1,1]-V[:,1,0]**2/V[:,0,0])
    cm=h[:,1,None]+slope[:,None]*(bn[None,:]-h[:,0,None])
    low=(-1.5-cm)/sd2[:,None]; high=(1.5-cm)/sd2[:,None]
    # Stable normal interval probabilities in both tails.
    mass=np.where(low>0,ndtr(-low)-ndtr(-high),ndtr(high)-ndtr(low))
    nodeweight=np.exp(-.5*((bn[None,:]-h[:,0,None])/sd1[:,None])**2)/(np.sqrt(2*np.pi)*sd1[:,None])
    nodeweight*=mass*bw[None,:]
    box=nodeweight.sum(axis=1)
    spread=np.einsum("ij,njk,kl,nil->n",ci,II,s,II)
    logp=-2*(n-1)*L-.5*n*spread+np.log(np.maximum(box,1e-300))+np.log(GW)
    prob=np.exp(logp-logsumexp(logp))
    idx=rng.choice(len(T),size=N,p=prob)
    theta[:,b]=T[idx]; logs[:,b]=L[idx]
    cdf=np.cumsum(nodeweight,axis=1)/box[:,None]
    cdf[:,-1]=1
    for start in range(0,N,10000):
        ix=idx[start:start+10000]; nn=len(ix)
        j=(rng.random(nn)[:,None]>cdf[ix]).sum(axis=1)
        b1=bn[j]; cmean=cm[ix,j]; sd=sd2[ix]
        lo=low[ix,j]; hi=high[ix,j]; u=rng.random(nn)
        positive=(lo>0)
        q=np.empty(nn)
        q[~positive]=ndtri(ndtr(lo[~positive])+u[~positive]*(ndtr(hi[~positive])-ndtr(lo[~positive])))
        q[positive]=-ndtri(ndtr(-hi[positive])+u[positive]*(ndtr(-lo[positive])-ndtr(-hi[positive])))
        beta[start:start+nn,ij[0]]=b1
        beta[start:start+nn,ij[1]]=cmean+sd*q
    pm=prob@T; ps=np.sqrt(prob@(T-pm)**2)
    print("pair",b,"independent posterior angle mean/sd",pm,ps,
          "gain mean",prob@G,"beta mean",beta[:,ij].mean(axis=0))

# Importance correction retains all cross-pair information in source covariance.
delta=np.linalg.inv(C)-np.linalg.inv(C0)
se,su=np.linalg.eigh(S)
K=su[:,se>1e-9]*np.sqrt(se[se>1e-9])
Dmean=np.empty((N,12)); mapped=np.empty((N,12,K.shape[1]))
for b,ij in enumerate(planes):
    c=np.cos(theta[:,b]); s=np.sin(theta[:,b]); ig=np.exp(-logs[:,b])
    u=m[ij[0]]-beta[:,ij[0]]; v=m[ij[1]]-beta[:,ij[1]]
    Dmean[:,ij[0]]=ig*(c*u+s*v)-mu[ij[0]]
    Dmean[:,ij[1]]=ig*(-s*u+c*v)-mu[ij[1]]
    mapped[:,ij[0],:]=ig[:,None]*(c[:,None]*K[ij[0]]+s[:,None]*K[ij[1]])
    mapped[:,ij[1],:]=ig[:,None]*(-s[:,None]*K[ij[0]]+c[:,None]*K[ij[1]])
correction=-.5*n*(np.einsum("ni,ij,nj->n",Dmean,delta,Dmean)
                     +np.einsum("nik,ij,njk->n",mapped,delta,mapped))
weight=np.exp(correction-logsumexp(correction))
print("full-covariance importance ESS",1/np.sum(weight**2),"of",N)
for b,ij in enumerate(planes):
    tm=weight@theta[:,b]; ts=np.sqrt(weight@((theta[:,b]-tm)**2))
    print("pair",b,"full posterior angle mean/sd",tm,ts,
          "gain mean",weight@np.exp(logs[:,b]),"beta mean",weight@beta[:,ij])
np.savez("/work/posterior_draws.npz",theta=theta,logs=logs,beta=beta,weight=weight)
