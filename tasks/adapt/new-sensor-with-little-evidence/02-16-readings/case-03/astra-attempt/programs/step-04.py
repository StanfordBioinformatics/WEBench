# WHY: Incorporate cross-pair covariance into sensor-parameter inference, using only supplied summary statistics.
import numpy as np
S=np.load('/work/source_arrays.npz'); M=np.load('/work/moments.npz')
F=np.load('/work/pair_posterior.npz')
C=M['C']; D=M['D']; m=M['mean']; pairs=M['pairs']; mu=S['mu']
C0=np.zeros_like(C)
for ix in pairs: C0[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
Q=np.linalg.inv(C)-np.linalg.inv(C0)
rng=np.random.default_rng(38428)
N=600000; batch=3000
params=np.empty((N,6,4)); logw=np.empty(N)
for b in range(6):
    pool=F['pair%d'%b]
    params[:,b,:]=pool[rng.integers(len(pool),size=N)]
for j in range(0,N,batch):
    p=params[j:j+batch]; k=len(p)
    B=np.zeros((k,12,12)); u=np.zeros((k,12))
    for b,ix in enumerate(pairs):
        t=p[:,b,0]; invg=np.exp(-p[:,b,1])
        ct=np.cos(t)*invg; st=np.sin(t)*invg
        B[:,ix[0],ix[0]]=ct; B[:,ix[0],ix[1]]=st
        B[:,ix[1],ix[0]]=-st; B[:,ix[1],ix[1]]=ct
        u[:,ix]=p[:,b,2:]
    BD=B@D@B.transpose(0,2,1)
    logw[j:j+k]=-8*(np.einsum('ij,tji->t',Q,BD)+np.einsum('ti,ij,tj->t',u,Q,u))
weights=np.exp(logw-logw.max()); weights/=weights.sum()
ess=1/np.sum(weights**2)
print("Importance ESS:",ess,"of",N, "largest weight",weights.max())
print("Logweight quantiles:",np.quantile(logw,[0,.01,.5,.99,1]))
def quantile(x,qs):
    ii=np.argsort(x)
    return np.interp(qs,np.cumsum(weights[ii]),x[ii])
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(pairs):
    p=params[:,b]; t=p[:,0]; g=np.exp(p[:,1]); u=p[:,2:]
    ct=np.cos(t); st=np.sin(t); a=mu[ix]+u
    beta=np.column_stack((m[ix[0]]-g*(ct*a[:,0]-st*a[:,1]),
                          m[ix[1]]-g*(st*a[:,0]+ct*a[:,1])))
    print("pair",b,"angle q05/50/95",quantile(np.degrees(t),[.05,.5,.95]),
          "mean",weights@np.degrees(t))
    print(" gain q05/50/95",quantile(g,[.05,.5,.95]))
    print(" beta mean",weights@beta,
          "std",np.sqrt(weights@(beta**2)-(weights@beta)**2))
    if b in [0,3]:
        print(" opposite-angle mass",weights@(t<0 if b==0 else t>0))
np.savez('/work/full_posterior_importance.npz',params=params,weights=weights)
idx=rng.choice(N,size=100000,p=weights)
np.save('/work/posterior_samples.npy',params[idx])
np.savez('/work/source_block_cov.npz',C0=C0,Q=Q)
