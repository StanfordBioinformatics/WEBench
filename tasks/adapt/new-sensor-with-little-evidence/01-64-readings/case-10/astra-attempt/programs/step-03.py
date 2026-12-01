# WHY: Integrate sensor-parameter uncertainty using only source/deployment moments
# and the stated bounds. This samples calibration parameters, not network inputs.
import numpy as np
from scipy.special import ndtr, ndtri
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
E = np.load("/work/covariance_estimate.npz")
C, S, m, n = M["C"], M["S"], M["m"], int(M["n"])
mu, P = D["mu"], D["P"]
L = np.linalg.inv(P)
Q = P.T @ P
planes = D["planes"].astype(int)
lim = 4*np.pi/9
lo = np.r_[np.full(6,-lim),np.full(6,-.4)]
hi = -lo
J = np.array([[0.,-1.],[1.,0.]])

def matrices(p):
    p = np.atleast_2d(p)
    A = np.zeros((len(p),12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        c,s = np.cos(p[:,b]),np.sin(p[:,b])
        g = np.exp(p[:,6+b])
        A[:,i,i]=g*c; A[:,i,j]=-g*s
        A[:,j,i]=g*s; A[:,j,j]=g*c
        B[:,i,i]=c/g; B[:,i,j]=s/g
        B[:,j,i]=-s/g; B[:,j,j]=c/g
    return A,B

def cov_logp(p,B):
    return -2*(n-1)*np.sum(p[:,6:],axis=1) \
           -.5*(n-1)*np.sum((Q@B)*(B@S),axis=(1,2))

def cov_grad(p):
    A,B = matrices(p)
    A,B=A[0],B[0]
    T=B@S@B.T
    G=-2*B.T@Q@T
    grad=np.empty(12)
    for b,ix in enumerate(planes):
        ab=A[np.ix_(ix,ix)]
        gb=G[np.ix_(ix,ix)]
        grad[b]=np.sum(gb*(J@ab))
        grad[6+b]=4+np.sum(gb*ab)
    return .5*(n-1)*grad

p0 = E["p"]
eps=1e-5
H=np.column_stack([(cov_grad(p0+eps*np.eye(12)[j])-cov_grad(p0-eps*np.eye(12)[j]))/(2*eps)
                   for j in range(12)])
H=(H+H.T)/2
print("moment curvature eigenvalues",np.linalg.eigvalsh(H))
proposal=np.linalg.cholesky(np.linalg.inv(H))
rng=np.random.default_rng(148937)
K=4
p=np.clip(p0+rng.normal(size=(K,12))@proposal.T*.25,lo+1e-6,hi-1e-6)
A,B=matrices(p)
F=A@L/np.sqrt(n)
c=m-np.einsum("kij,j->ki",A,mu)
beta=np.clip(c,-1.49,1.49)
w=np.linalg.solve(F,(beta-c)[...,None])[...,0]
lp=cov_logp(p,B)
scale=2.38/np.sqrt(12)
steps,burn,thin=85000,15000,10
saved=[]
acc=np.zeros(K)
window_acc=0.
# In these coordinates beta=m-A*mu+A*L*w/sqrt(n). The Jacobian removes
# one sample from the covariance likelihood; w has a standard normal density.
for it in range(steps):
    pp=p+scale*(rng.normal(size=(K,12))@proposal.T)
    Ap,Bp=matrices(pp)
    Fp=Ap@L/np.sqrt(n)
    cp=m-np.einsum("kij,j->ki",Ap,mu)
    betap=cp+np.einsum("kij,kj->ki",Fp,w)
    lpp=cov_logp(pp,Bp)
    valid=np.all((pp>=lo)&(pp<=hi),axis=1)&np.all(np.abs(betap)<=1.5,axis=1)
    take=valid&(np.log(rng.random(K)) < lpp-lp)
    p[take]=pp[take]; A[take]=Ap[take]; B[take]=Bp[take]
    F[take]=Fp[take]; c[take]=cp[take]; beta[take]=betap[take]; lp[take]=lpp[take]
    acc+=take
    window_acc+=np.sum(take)
    # Exact coordinate Gibbs steps for the truncated normal shift distribution.
    for j in rng.permutation(12):
        a=F[:,:,j]
        rest=beta-a*w[:,j,None]
        low=(-1.5-rest)/a
        high=(1.5-rest)/a
        lower=np.max(np.minimum(low,high),axis=1)
        upper=np.min(np.maximum(low,high),axis=1)
        u=ndtr(lower)+rng.random(K)*(ndtr(upper)-ndtr(lower))
        new=ndtri(np.clip(u,1e-15,1-1e-15))
        beta+=a*(new-w[:,j])[:,None]
        w[:,j]=new
    if it<burn and (it+1)%1000==0:
        rate=window_acc/(1000*K)
        scale*=np.exp(np.clip(rate-.25,-.1,.1))
        window_acc=0.
    if it>=burn and (it-burn)%thin==0:
        saved.append(np.concatenate([p,w],axis=1).copy())

samples=np.stack(saved)
flat=samples.reshape(-1,24)
ps,ws=flat[:,:12],flat[:,12:]
As,Bs=matrices(ps)
Fs=As@L/np.sqrt(n)
centers=m+np.einsum("kij,kj->ki",Fs,ws)
betas=centers-np.einsum("kij,j->ki",As,mu)
Bbar=Bs.mean(axis=0)
Bbeta=np.einsum("kij,kj->ki",Bs,betas).mean(axis=0)
inverse_center=np.linalg.solve(Bbar,mu+Bbeta)
Abar=As.mean(axis=0)
centerbar=centers.mean(axis=0)
Vbar=(As@C@As.transpose(0,2,1)).mean(axis=0)
Vmean=np.cov(centers,rowvar=False,ddof=0)
Blinear=C@Abar.T@np.linalg.inv(Vbar+Vmean)
def rhat(a):
    length,chains,dim=a.shape
    between=length*np.var(a.mean(axis=0),axis=0,ddof=1)
    within=np.var(a,axis=0,ddof=1).mean(axis=0)
    return np.sqrt(((length-1)/length*within+between/length)/within)
print("acceptance rates",acc/steps,"final proposal scale",scale)
print("parameter Rhat",rhat(samples[:,:,:12]))
print("angle mean deg",np.degrees(ps[:,:6].mean(axis=0)))
print("angle sd deg",np.degrees(ps[:,:6].std(axis=0)))
print("loggain mean",ps[:,6:].mean(axis=0))
print("loggain sd",ps[:,6:].std(axis=0))
print("beta posterior mean",betas.mean(axis=0))
print("beta posterior sd",betas.std(axis=0))
print("posterior mean sensor center",centerbar)
print("posterior-mean inverse center",inverse_center)
print("deployment sample mean",m)
print("inverse mean vs linear-estimator relative difference",
      np.linalg.norm(Blinear-Bbar)/np.linalg.norm(Bbar))
np.savez("/work/calibration_posterior.npz",
         samples=samples, Bbar=Bbar, Bbeta=Bbeta, inverse_center=inverse_center,
         Abar=Abar, centerbar=centerbar, Vbar=Vbar, Vmean=Vmean, Blinear=Blinear)
