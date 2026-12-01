# WHY: Combine pairwise sensor posteriors using the full source covariance; sample parameters, not network behavior.
import numpy as np
D=np.load('/work/calibration_stats.npz')
G=np.load('/work/block_posterior.npz')
C=D['C']; scatter=D['scatter']; m=D['m']; mu=D['mu']
planes=D['planes']; n=int(D['n'])
rng=np.random.default_rng(732819)
N=500000
theta=np.empty((N,6)); ell=np.empty((N,6)); t=np.empty((N,12))
for b,ix in enumerate(planes):
    sel=rng.choice(len(G['theta']),N,p=G[f'p{b}'])
    theta[:,b]=G['theta'][sel]; ell[:,b]=G['logg'][sel]
    A=G['A'][sel]
    amu=A@mu[ix]
    H=A@np.linalg.cholesky(C[np.ix_(ix,ix)])/np.sqrt(n)
    pending=np.arange(N)
    loops=0
    while len(pending):
        trial=m[ix]+np.einsum('nij,nj->ni',H[pending],rng.standard_normal((len(pending),2)))
        good=np.all(np.abs(trial-amu[pending])<=1.5,axis=1)
        t[np.ix_(pending[good],ix)]=trial[good]
        pending=pending[~good]
        loops+=1
    print('pair',b,'mean sampling rounds',loops)

C0=np.zeros_like(C)
for ix in planes:
    C0[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
Qdiff=np.linalg.inv(C)-np.linalg.inv(C0)
logw=np.empty(N)
for start in range(0,N,4096):
    sl=slice(start,min(N,start+4096)); k=len(theta[sl])
    Ai=np.zeros((k,12,12))
    for b,(i,j) in enumerate(planes):
        co=np.cos(theta[sl,b])*np.exp(-ell[sl,b])
        si=np.sin(theta[sl,b])*np.exp(-ell[sl,b])
        Ai[:,i,i]=co; Ai[:,i,j]=si
        Ai[:,j,i]=-si; Ai[:,j,j]=co
    H=Ai@scatter@Ai.transpose(0,2,1)
    r=np.einsum('nij,nj->ni',Ai,m-t[sl])
    logw[sl]=-.5*np.einsum('ij,nji->n',Qdiff,H)-.5*n*np.einsum('ni,ij,nj->n',r,Qdiff,r)
w=np.exp(logw-logw.max()); w/=w.sum()
print('importance effective sample size',1/np.sum(w*w))
for b,ix in enumerate(planes):
    a=w@theta[:,b]; e=w@ell[:,b]
    sa=np.sqrt(w@((theta[:,b]-a)**2))
    se=np.sqrt(w@((ell[:,b]-e)**2))
    print('pair',ix,'angle mean/sd degrees',np.array([a,sa])*180/np.pi,
          'loggain mean/sd',e,se)
print('posterior deployment mean',w@t)
print('observed deployment mean',m)
np.savez('/work/sensor_posterior_samples.npz',theta=theta,ell=ell,t=t,logw=logw)
