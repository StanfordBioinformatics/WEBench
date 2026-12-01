# WHY: Combine pairwise sensor-moment calculations using the full source
# covariance, then derive posterior affine moments. No network behavior is used.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz")
S=np.load("/work/sensor_stats.npz")
F=np.load("/work/pair_quadrature.npz")
mu=D["mu"]; P=D["P"]; C=S["C"]; m=S["mean"]; H=S["scatter"]; n=int(S["n"])
planes=D["planes"].astype(int)
N=2**19
u=qmc.Sobol(6,scramble=True,seed=312409).random_base2(19)
pars=np.empty((N,6,4))
Q0=np.zeros((12,12))
for b,ij in enumerate(planes):
    par=F[f"param{b}"]; w=F[f"weight{b}"]
    ix=np.searchsorted(np.cumsum(w),u[:,b]).clip(max=len(w)-1)
    pars[:,b,:]=par[ix]
    Q0[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Q=P.T@P
delta=Q-Q0
ev,U=np.linalg.eigh(H)
keep=ev>1e-9
root=U[:,keep]*np.sqrt(ev[keep])[None,:]
logw=np.empty(N)
for start in range(0,N,4096):
    stop=min(start+4096,N); par=pars[start:stop]; nb=stop-start
    r=np.empty((nb,12)); V=np.empty((nb,12,root.shape[1]))
    for b,ij in enumerate(planes):
        th=par[:,b,0]; ig=np.exp(-par[:,b,1])
        co=np.cos(th)*ig; si=np.sin(th)*ig
        d=m[ij][None,:]-par[:,b,2:]
        r[:,ij[0]]=co*d[:,0]+si*d[:,1]-mu[ij[0]]
        r[:,ij[1]]=-si*d[:,0]+co*d[:,1]-mu[ij[1]]
        V[:,ij[0],:]=co[:,None]*root[ij[0]]+si[:,None]*root[ij[1]]
        V[:,ij[1],:]=-si[:,None]*root[ij[0]]+co[:,None]*root[ij[1]]
    qmean=np.sum((r@delta)*r,axis=1)
    qscatter=np.einsum("nik,ij,njk->n",V,delta,V,optimize=True)
    logw[start:stop]=-.5*(n*qmean+qscatter)
w=np.exp(logw-logsumexp(logw))
print("full-covariance importance ESS",1/np.sum(w*w),"of",N)
np.savez("/work/sensor_posterior_samples.npz",parameters=pars,weight=w)
T=np.zeros((12,12,12))
t=np.empty((N,12)); mn=np.empty((N,12))
Bmean=np.zeros((12,12)); inverse_beta=np.empty((N,12))
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for b,(i,j) in enumerate(planes):
    th=pars[:,b,0]; ell=pars[:,b,1]; beta=pars[:,b,2:]
    g=np.exp(ell); co=np.cos(th); si=np.sin(th)
    t[:,2*b]=g*co; t[:,2*b+1]=g*si
    T[2*b,i,i]=T[2*b,j,j]=1
    T[2*b+1,i,j]=-1; T[2*b+1,j,i]=1
    mn[:,i]=g*(co*mu[i]-si*mu[j])+beta[:,0]
    mn[:,j]=g*(si*mu[i]+co*mu[j])+beta[:,1]
    Bmean[i,i]=Bmean[j,j]=w@(co/g)
    Bmean[i,j]=w@(si/g); Bmean[j,i]=-Bmean[i,j]
    inverse_beta[:,i]=(co*beta[:,0]+si*beta[:,1])/g
    inverse_beta[:,j]=(-si*beta[:,0]+co*beta[:,1])/g
    meanpar=w@pars[:,b,:]
    sd=np.sqrt(w@((pars[:,b,:]-meanpar)**2))
    print("pair",b,"angle mean/sd (deg)",meanpar[0]*180/np.pi,sd[0]*180/np.pi,
          "P(negative)",w[th<0].sum(),"gain mean",w@g,
          "beta mean",meanpar[2:])
tmean=w@t; tt=t.T@(w[:,None]*t)
Amean=np.einsum("k,kij->ij",tmean,T)
newmean=w@mn
meancov=mn.T@(w[:,None]*mn)-np.outer(newmean,newmean)
sensorcov=np.einsum("kl,kia,ab,ljb->ij",tt,T,C,T,optimize=True)
V=sensorcov+meancov
V=(V+V.T)/2
K=np.linalg.solve(V,Amean@C).T
R=C-K@Amean@C
R=(R+R.T)/2
Rz=P@R@P.T
print("posterior predictive sensor mean",newmean)
print("posterior predictive covariance diagonal",np.diag(V))
print("normalized residual covariance eigenvalues",np.linalg.eigvalsh(Rz))
print("mean squared error in whitened units",np.trace(Rz))
print("conditional first-layer preactivation variance",
      np.einsum("ij,jk,ik->i",D["W1"],Rz,D["W1"],optimize=True))
np.savez("/work/calibration_posterior.npz",
         Amean=Amean,newmean=newmean,newcov=V,K=K,R=R,Rz=Rz,
         Bmean=Bmean,inverse_beta_mean=w@inverse_beta,
         source_C=C,sensorcov=sensorcov,meancov=meancov)
