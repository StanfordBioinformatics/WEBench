
import numpy as np
from scipy.special import logsumexp
def gmm(x,k,seed=0,floor=0.002,maxiter=400):
    rng=np.random.default_rng(seed); n,d=x.shape
    means=x[rng.choice(n,k,replace=False)].copy()
    cov=np.repeat((np.cov(x.T)+floor*np.eye(d))[None],k,axis=0)
    mix=np.ones(k)/k; last=-np.inf
    for it in range(maxiter):
        logs=[]
        for j in range(k):
            v=x-means[j]
            ld=np.linalg.slogdet(cov[j])[1]
            logs.append(np.log(mix[j])-0.5*(d*np.log(2*np.pi)+ld+np.sum((v@np.linalg.inv(cov[j]))*v,axis=1)))
        logs=np.stack(logs,axis=1); den=logsumexp(logs,axis=1)
        resp=np.exp(logs-den[:,None]); ll=den.sum()
        if ll-last<1e-7 and it>5: break
        last=ll; count=resp.sum(axis=0)+1e-8
        mix=count/count.sum(); means=(resp.T@x)/count[:,None]
        for j in range(k):
            v=x-means[j]
            cov[j]=(v.T*resp[:,j])@v/count[j]+floor*np.eye(d)
    return ll,means,cov,resp
def best_gmm(x,k,nseed=24):
    return max([gmm(x,k,seed) for seed in range(nseed)],key=lambda t:t[0])
