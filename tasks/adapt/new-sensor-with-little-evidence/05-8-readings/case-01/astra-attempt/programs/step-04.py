# WHY: Refine moment-based sensor calibration by importance sampling the full covariance model.
# All likelihoods use only m, S, source mu/C, and the stated parameter bounds.
import numpy as np
from scipy.special import ndtr,ndtri,logsumexp
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
G=np.load("/work/block_posterior.npz")
C,S,m=M["C"],M["S"],M["m"]; mu=D["mu"]; planes=D["planes"].astype(int)
n=8; N=600000; rng=np.random.default_rng(419281)
gridA=G["A"]; nt=len(G["theta"]); ng=len(G["lg"])
idx=np.empty((N,6),np.int32); beta=np.empty((N,12))
for b,ix in enumerate(planes):
    idx[:,b]=rng.choice(len(gridA),size=N,p=G[f"p{b}"])
    A=gridA[idx[:,b]]
    v=(A@C[np.ix_(ix,ix)]@A.transpose(0,2,1))/n
    d=m[ix]-np.einsum("kij,j->ki",A,mu[ix])
    s0=np.sqrt(v[:,0,0]); slope=v[:,1,0]/v[:,0,0]
    sc=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    low=ndtr((-1.5-d[:,0])/s0); high=ndtr((1.5-d[:,0])/s0)
    pending=np.arange(N); trials=0
    while len(pending):
        j=pending
        u=low[j]+rng.random(len(j))*(high[j]-low[j])
        b0=d[j,0]+s0[j]*ndtri(np.clip(u,1e-15,1-1e-15))
        cm=d[j,1]+slope[j]*(b0-d[j,0])
        lo=ndtr((-1.5-cm)/sc[j]); hi=ndtr((1.5-cm)/sc[j])
        keep=rng.random(len(j))<(hi-lo)
        k=j[keep]
        beta[k,ix[0]]=b0[keep]
        u=lo[keep]+rng.random(len(k))*(hi[keep]-lo[keep])
        beta[k,ix[1]]=cm[keep]+sc[k]*ndtri(np.clip(u,1e-15,1-1e-15))
        pending=j[~keep]; trials+=1
        if trials>10000: raise RuntimeError("Unexpectedly slow truncated-normal sampling")
    print("Sampled plane",b,"truncation rounds",trials)
Cb=np.zeros_like(C)
for ix in planes: Cb[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
K=np.linalg.inv(C)-np.linalg.inv(Cb)
logw=np.empty(N)
for lo in range(0,N,10000):
    hi=min(lo+10000,N); q=hi-lo
    B=np.zeros((q,12,12))
    for b,ix in enumerate(planes):
        Ab=gridA[idx[lo:hi,b]]
        Bb=Ab.transpose(0,2,1)/np.linalg.det(Ab)[:,None,None]
        for j in range(2):
            for k in range(2): B[:,ix[j],ix[k]]=Bb[:,j,k]
    delta=np.einsum("kij,kj->ki",B,m-beta[lo:hi])-mu
    tr=np.sum((K@B)*(B@S),axis=(1,2))
    logw[lo:hi]=-.5*n*(tr+np.einsum("ki,ij,kj->k",delta,K,delta))
weight=np.exp(logw-logsumexp(logw))
print("Importance effective sample size:",1/np.sum(weight**2),"of",N)
print("Largest importance mass:",weight.max())
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(planes):
    t=G["theta"][idx[:,b]//ng]; gain=np.exp(G["lg"][idx[:,b]%ng])
    order=np.argsort(t); quant=np.interp([.05,.5,.95],np.cumsum(weight[order]),t[order])
    print("plane",b,"mean angle",np.degrees(weight@t),"angle quantiles",np.degrees(quant),
          "positive probability",weight[t>0].sum())
    print("mean gain",weight@gain,"mean beta",weight@beta[:,ix])
np.savez("/work/calibration_samples.npz",idx=idx,beta=beta,logw=logw,weight=weight)
