# WHY: Quantify sensor uncertainty using only mean/covariance equations and uniform priors over the stated parameter bounds.
import numpy as np, sys
from scipy.special import gammaln, logsumexp
sys.path.insert(0,'/work')
from sensor_model import *
R=np.load('/work/moment_map.npz')
qmap=R['q']; H=R['H']
basis=[]
for ij in planes:
    E=np.zeros((12,12)); E[np.ix_(ij,ij)]=np.eye(2); basis.append(E)
for ij in planes:
    E=np.zeros((12,12)); E[np.ix_(ij,ij)]=J; basis.append(E)
basis=np.array(basis)
F=np.einsum('ab,kbc,cd,lad->kl',K,basis,S,basis,optimize=True)
F=(F+F.T)/2
def batch_objective(Q):
    cs=np.exp(-Q[:,6:12])*np.cos(Q[:,:6])
    sn=-np.exp(-Q[:,6:12])*np.sin(Q[:,:6])
    coeff=np.concatenate([cs,sn],axis=1)
    v=m-Q[:,12:]
    u=np.zeros_like(v)
    for b,(i,j) in enumerate(planes):
        u[:,i]=cs[:,b]*v[:,i]-sn[:,b]*v[:,j]-mu[i]
        u[:,j]=sn[:,b]*v[:,i]+cs[:,b]*v[:,j]-mu[j]
    return n*(2*Q[:,6:12].sum(axis=1)+.5*np.einsum('bi,ij,bj->b',coeff,F,coeff,optimize=True)
              +.5*np.einsum('bi,ij,bj->b',u,K,u,optimize=True))
print("batch objective verification",batch_objective(qmap[None,:])[0]-objective(qmap,False))
rng=np.random.default_rng(912480)
loc=qmap.copy()
scale=np.linalg.inv(H)
df=12.
all_reports=[]
for stage,N in enumerate([200000,300000,600000,800000]):
    L=np.linalg.cholesky(scale)
    logdet=np.linalg.slogdet(scale)[1]
    c=gammaln((df+24)/2)-gammaln(df/2)-12*np.log(df*np.pi)-.5*logdet
    qs=[]; lws=[]
    for start in range(0,N,20000):
        size=min(20000,N-start)
        Z=rng.standard_normal((size,24))
        radial=np.sqrt(df/rng.chisquare(df,size))
        Q=loc+(Z@L.T)*radial[:,None]
        valid=np.all((Q>=lo)&(Q<=hi),axis=1)
        if np.any(valid):
            q=Q[valid]
            maha=np.sum(Z[valid]**2,axis=1)*radial[valid]**2
            logpdf=c-(df+24)/2*np.log1p(maha/df)
            lw=-batch_objective(q)-logpdf
            qs.append(q); lws.append(lw)
    Q=np.concatenate(qs); lw=np.concatenate(lws)
    weights=np.exp(lw-logsumexp(lw))
    mean=weights@Q
    centered=Q-mean
    cov=(centered.T*weights)@centered
    ess=1/np.sum(weights**2)
    lognorm=logsumexp(lw)-np.log(N)
    print("stage",stage,"valid",len(Q),"ESS",round(ess,1),"max weight",weights.max(),"log integral",lognorm)
    print("posterior mean angles",np.round(mean[:6]*180/np.pi,3))
    print("posterior mean gains",np.round(weights@np.exp(Q[:,6:12]),5))
    print("posterior mean beta",np.round(mean[12:],5))
    print("parameter SD",np.round(np.sqrt(np.diag(cov)),5))
    all_reports.append(np.r_[len(Q),ess,lognorm,mean])
    if stage==3:
        np.savez('/work/sensor_posterior.npz',q=Q,weights=weights,mean=mean,cov=cov,reports=np.array(all_reports))
    loc=mean
    scale=cov*((df-2)/df)*1.15 + 1e-10*np.eye(24)
np.savez('/work/sensor_quadratic.npz',F=F,basis=basis)
