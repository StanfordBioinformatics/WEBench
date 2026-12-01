# WHY: Infer bounded sensor parameters from source/deployment moments only,
# using a maximum-entropy Gaussian model; no network behavior is evaluated.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source.npz")
mu=D["mu"]; P=D["P"]; planes=D["planes"].astype(int)
H=np.linalg.inv(P); C=H@H.T; Ci=np.linalg.inv(C)
X=D["deploy_x"]; n=len(X); m=X.mean(0)
S=(X-m).T@(X-m)/n
rng=np.random.default_rng(51084)
N=300000
nt,ng,nq=281,81,20
lim=4*np.pi/9
theta_grid=(np.arange(nt)+.5)*(2*lim/nt)-lim
lg_grid=(np.arange(ng)+.5)*(.8/ng)-.4
tg,lg=np.meshgrid(theta_grid,lg_grid,indexing="ij")
t=tg.ravel(); l=lg.ravel()
co=np.cos(t); si=np.sin(t); g=np.exp(l)
q,qw=leggauss(nq)
qb0,qb1=np.meshgrid(1.5*q,1.5*q,indexing="ij")
qb=np.stack([qb0.ravel(),qb1.ravel()],axis=1)
qweights=np.outer(qw/2,qw/2).ravel()
logqw=np.log(qweights)
angles=np.empty((N,6)); loggains=np.empty((N,6)); beta=np.empty((N,12))
Cb=np.zeros_like(C)
gridprob=[]
for b,ids in enumerate(planes):
    c=C[np.ix_(ids,ids)]
    Cb[np.ix_(ids,ids)]=c
    ci=np.linalg.inv(c); s=S[np.ix_(ids,ids)]
    c00=n/g**2*(co**2*ci[0,0]-2*co*si*ci[0,1]+si**2*ci[1,1])
    c01=n/g**2*(co*si*(ci[0,0]-ci[1,1])+(co**2-si**2)*ci[0,1])
    c11=n/g**2*(si**2*ci[0,0]+2*co*si*ci[0,1]+co**2*ci[1,1])
    shift0=m[ids[0]]-g*(co*mu[ids[0]]-si*mu[ids[1]])
    shift1=m[ids[1]]-g*(si*mu[ids[0]]+co*mu[ids[1]])
    d0=shift0[:,None]-qb[None,:,0]
    d1=shift1[:,None]-qb[None,:,1]
    lb=-.5*(c00[:,None]*d0*d0+2*c01[:,None]*d0*d1+c11[:,None]*d1*d1)+logqw
    lint=logsumexp(lb,axis=1)
    lprob=-2*n*l-.5*(c00*s[0,0]+2*c01*s[0,1]+c11*s[1,1])+lint
    prob=np.exp(lprob-logsumexp(lprob))
    gridprob.append(prob.reshape(nt,ng))
    cdf=np.cumsum(np.exp(lb-lint[:,None]),axis=1)
    ix=rng.choice(len(t),size=N,p=prob)
    angles[:,b]=t[ix]; loggains[:,b]=l[ix]
    qi=np.empty(N,dtype=int)
    for start in range(0,N,4000):
        stop=min(N,start+4000)
        u=rng.random(stop-start)
        qi[start:stop]=(cdf[ix[start:stop]]<u[:,None]).sum(1).clip(max=nq*nq-1)
    beta[:,ids]=qb[qi]
    print("independent plane",b,"angle mean/sd",
          float(prob@t),float(np.sqrt(prob@(t-prob@t)**2)),
          "log-gain mean/sd",float(prob@l),float(np.sqrt(prob@(l-prob@l)**2)))
    del d0,d1,lb,cdf

# Importance correction includes all cross-plane source covariance terms.
diff=Ci-np.linalg.inv(Cb)
ev,U=np.linalg.eigh(S)
F=U[:,-3:]*np.sqrt(np.maximum(ev[-3:],0))[None,:]
QF=np.empty((N,12,3)); residual=np.empty((N,12))
invco=np.cos(angles)*np.exp(-loggains)
invsi=np.sin(angles)*np.exp(-loggains)
for b,(i,j) in enumerate(planes):
    a=invco[:,b]; v=invsi[:,b]
    QF[:,i,:]=a[:,None]*F[i]+v[:,None]*F[j]
    QF[:,j,:]=-v[:,None]*F[i]+a[:,None]*F[j]
    residual[:,i]=a*(m[i]-beta[:,i])+v*(m[j]-beta[:,j])-mu[i]
    residual[:,j]=-v*(m[i]-beta[:,i])+a*(m[j]-beta[:,j])-mu[j]
logiw=-.5*n*(np.einsum("nia,ij,nja->n",QF,diff,QF,optimize=True)
             +np.einsum("ni,ij,nj->n",residual,diff,residual,optimize=True))
weights=np.exp(logiw-logsumexp(logiw))
ess=1/(weights@weights)
print("full-covariance importance ESS",ess,"of",N)
def wquantile(v,qs):
    ix=np.argsort(v)
    return np.interp(qs,np.cumsum(weights[ix]),v[ix])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b,ids in enumerate(planes):
    print("plane",b,"angle q05/q50/q95",wquantile(angles[:,b],[.05,.5,.95]),
          "gain q05/q50/q95",wquantile(np.exp(loggains[:,b]),[.05,.5,.95]),
          "beta mean",weights@beta[:,ids])

# Posterior predictive moments and a moment-derived affine inverse.
a=np.exp(loggains)*np.cos(angles)
v=np.exp(loggains)*np.sin(angles)
EA=np.zeros((12,12)); EQ=np.zeros((12,12))
M=np.empty((N,12)); Qbeta=np.empty((N,12))
J=np.array([[0.,-1.],[1.,0.]])
for b,(i,j) in enumerate(planes):
    EA[np.ix_([i,j],[i,j])]=(weights@a[:,b])*np.eye(2)+(weights@v[:,b])*J
    EQ[np.ix_([i,j],[i,j])]=(weights@invco[:,b])*np.eye(2)-(weights@invsi[:,b])*J
    M[:,i]=a[:,b]*mu[i]-v[:,b]*mu[j]+beta[:,i]
    M[:,j]=v[:,b]*mu[i]+a[:,b]*mu[j]+beta[:,j]
    Qbeta[:,i]=invco[:,b]*beta[:,i]+invsi[:,b]*beta[:,j]
    Qbeta[:,j]=-invsi[:,b]*beta[:,i]+invco[:,b]*beta[:,j]
aa=a.T@(weights[:,None]*a)
av=a.T@(weights[:,None]*v)
vv=v.T@(weights[:,None]*v)
EC=np.empty((12,12))
for b,ids in enumerate(planes):
    for k,jds in enumerate(planes):
        c=C[np.ix_(ids,jds)]
        EC[np.ix_(ids,jds)]=(aa[b,k]*c+av[k,b]*(J@c)
                              +av[b,k]*(c@J.T)+vv[b,k]*(J@c@J.T))
mbar=weights@M
predcov=EC+(M-mbar).T@(weights[:,None]*(M-mbar))
L=H@EA.T@np.linalg.inv(predcov)
R=np.eye(12)-L@predcov@L.T
R=(R+R.T)/2
r1=np.einsum("ij,jk,ik->i",D["W1"],R,D["W1"])
print("posterior predictive mean",mbar)
print("affine inverse residual eigenvalues",np.linalg.eigvalsh(R))
print("first-layer residual variances",r1)
print("first-layer total row variances",np.sum(D["W1"]**2,axis=1))
np.savez("/work/sensor_posterior.npz",angles=angles,loggains=loggains,beta=beta,weights=weights,
         EA=EA,EQ=EQ,EQbeta=weights@Qbeta,mbar=mbar,predcov=predcov,L=L,R=R,
         theta_grid=theta_grid,lg_grid=lg_grid,gridprob=np.array(gridprob))
