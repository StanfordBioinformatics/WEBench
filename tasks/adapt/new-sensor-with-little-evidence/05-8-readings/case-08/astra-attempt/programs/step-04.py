# WHY: Use importance integration to include the full source covariance and derive
# an affine minimum-mean-square sensor correction from posterior moments only.
import numpy as np
from scipy.special import ndtr,ndtri,logsumexp
D=np.load('/work/source_arrays.npz'); S=np.load('/work/sensor_stats.npz')
G=np.load('/work/pair_posteriors.npz')
C=S['C']; m=S['mean']; n=int(S['n']); planes=S['planes']; mu=D['mu']
Q=(n-1)*S['S']; H=np.linalg.inv(C)
Hblock=np.zeros((12,12))
for ij in planes:
    Hblock[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Delta=H-Hblock
rng=np.random.default_rng(371904)
N=262144
As=np.zeros((N,6,2,2)); Ts=np.zeros_like(As)
beta=np.empty((N,12)); ang=np.empty((N,6)); lg=np.empty((N,6))
for b,ij in enumerate(planes):
    idx=rng.choice(len(G['theta']),size=N,p=G[f'p{b}'])
    ang[:,b]=G['theta'][idx]; lg[:,b]=G['loggain'][idx]
    As[:,b]=G['A'][idx]
    Ts[:,b]=As[:,b].transpose(0,2,1)/np.exp(2*lg[:,b,None,None])
    center=G[f'center{b}'][idx]; V=G[f'V{b}'][idx]
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2))
    rho=V[:,0,1]/(sd[:,0]*sd[:,1])
    lo=(-1.5-center)/sd; hi=(1.5-center)/sd
    # Condition first on the coordinate with the smaller marginal box mass.
    masses=ndtr(hi)-ndtr(lo)
    first=np.argmin(masses,axis=1); second=1-first
    rr=np.arange(N)
    lo0=lo[rr,first]; hi0=hi[rr,first]
    lo1=lo[rr,second]; hi1=hi[rr,second]
    qlo=ndtr(lo0); qhi=ndtr(hi0); sv=np.sqrt(1-rho*rho)
    z=np.empty((N,2)); pending=np.arange(N); rounds=0
    while len(pending):
        ids=pending
        a=ndtri(np.clip(qlo[ids]+rng.random(len(ids))*(qhi[ids]-qlo[ids]),1e-15,1-1e-15))
        low=ndtr((lo1[ids]-rho[ids]*a)/sv[ids])
        high=ndtr((hi1[ids]-rho[ids]*a)/sv[ids])
        good=rng.random(len(ids)) < (high-low)
        acc=ids[good]
        z[acc,first[acc]]=a[good]
        zz=ndtri(np.clip(low[good]+rng.random(len(acc))*(high[good]-low[good]),1e-15,1-1e-15))
        z[acc,second[acc]]=rho[acc]*a[good]+sv[acc]*zz
        pending=ids[~good]; rounds+=1
        if rounds>10000: raise RuntimeError("Truncation rejection did not converge")
    beta[:,ij]=center+sd*z
    print("pair",b,"truncated-normal sampling rounds",rounds)
e=np.empty((N,12))
for b,ij in enumerate(planes):
    e[:,ij]=np.einsum('nij,nj->ni',Ts[:,b],m[ij]-beta[:,ij])-mu[ij]
trace=np.zeros(N)
for b,ij in enumerate(planes):
    for c,kl in enumerate(planes):
        if c<b: continue
        U=np.einsum('nik,kl,njl->nij',Ts[:,b],Q[np.ix_(ij,kl)],Ts[:,c])
        trace+=(1 if b==c else 2)*np.einsum('nij,ij->n',U,Delta[np.ix_(ij,kl)])
logw=-.5*(trace+n*np.einsum('ni,ij,nj->n',e,Delta,e))
weights=np.exp(logw-logsumexp(logw))
print("importance ESS",1/(weights@weights),"of",N, "largest weight",weights.max())
center=beta.copy()
EA=np.zeros((12,12)); ET=np.zeros((12,12)); E_Tbeta=np.zeros(12)
ECov=np.zeros((12,12))
for b,ij in enumerate(planes):
    center[:,ij]+=np.einsum('nij,j->ni',As[:,b],mu[ij])
    EA[np.ix_(ij,ij)]=np.einsum('n,nij->ij',weights,As[:,b])
    ET[np.ix_(ij,ij)]=np.einsum('n,nij->ij',weights,Ts[:,b])
    E_Tbeta[ij]=np.einsum('n,nij,nj->i',weights,Ts[:,b],beta[:,ij])
    for c,kl in enumerate(planes):
        ECov[np.ix_(ij,kl)]=np.einsum('n,nik,kl,njl->ij',weights,As[:,b],C[np.ix_(ij,kl)],As[:,c])
mc=weights@center
dc=center-mc
VC=np.einsum('n,ni,nj->ij',weights,dc,dc)
predictive_cov=ECov+VC
K=np.linalg.solve(predictive_cov,EA@C).T
Pnew=D['P']@K
Vres=D['P']@(C-K@EA@C)@D['P'].T
Vres=(Vres+Vres.T)/2
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("posterior angle means deg",np.degrees(weights@ang))
print("posterior gain means",weights@np.exp(lg))
print("posterior offset means",weights@beta)
print("predictive sensor mean",mc)
print("posterior mean uncertainty sd",np.sqrt(np.diag(VC)))
print("normalized affine reconstruction residual eigenvalues",np.linalg.eigvalsh(Vres))
print("first-layer affine residual variances",np.einsum('ij,jk,ik->i',D['W1'],Vres,D['W1']))
print("source first-layer variance",np.sum(D['W1']**2,axis=1))
np.savez('/work/sensor_posterior_samples.npz',angle=ang,loggain=lg,beta=beta,weights=weights)
np.savez('/work/posterior_moments.npz',EA=EA,ET=ET,E_Tbeta=E_Tbeta,ECov=ECov,
         mean=mc,mean_cov=VC,predictive_cov=predictive_cov,K=K,Pnew=Pnew,Vres=Vres)
names=['mu','P','W1','b1','W2','b2','W3','b3']
answer={k:D[k].copy() for k in names}
answer['mu']=mc
answer['P']=Pnew
np.savez('/work/answer.npz',**answer)
