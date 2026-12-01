# WHY: Construct fixed rank-32 candidates using weight-matrix objectives and supplied-data summaries only.
import numpy as np, json
from scipy.special import ndtr
from scipy.stats import multivariate_normal
A=np.load("/work/source_arrays.npz")
T=np.load("/work/moments.npz")
W0,b,M,L=[A[k] for k in ("W","b","M","L")]
mu=T["xmean"]
XC=T["xcov"]*(4/3)
G=T["gcov"]
pimg=mu.reshape(8,8)
pimg=.5*pimg+.25*np.vstack([pimg[:1],pimg[:-1]])+.25*np.vstack([pimg[1:],pimg[-1:]])
v=.6*pimg.ravel()*(1-pimg.ravel())+.0015
v *= np.trace(XC)/v.sum()
r,c=np.indices((8,8))
dr=r.ravel()[:,None]-r.ravel()[None,:]
dc=c.ravel()[:,None]-c.ravel()[None,:]
kernel=np.exp(-np.sqrt((dr/1.5)**2+(dc/.9)**2))
S=np.sqrt(v[:,None]*v[None,:])*(.85*kernel+.15*np.eye(64))
gs=np.sqrt(np.maximum(np.diag(G),1e-12))
GC=G/(gs[:,None]*gs[None,:])*np.sqrt(v[:,None]*v[None,:])
Csp=.75*S+.25*XC
Cde=.75*GC+.20*XC+.05*np.diag(v)
Ch=.5*(Csp+Cde)
def second(C):
    return C+np.outer(mu,mu)+1e-7*np.eye(64)
Cs={"spatial":second(Csp), "decoder":second(Cde), "hybrid":second(Ch)}
# Marginal and joint gate probabilities under a Gaussian moment model.
# These are analytic distributional calculations, not pointwise activations.
Q=W0@Ch@W0.T
sd=np.sqrt(np.maximum(np.diag(Q),1e-12))
t=(W0@mu+b)/sd
prob=ndtr(t)
Pind=prob[:,None]*prob[None,:]
np.fill_diagonal(Pind,prob)
Pjoint=np.empty((128,128))
for i in range(128):
    Pjoint[i,i]=prob[i]
    for j in range(i):
        rho=np.clip(Q[i,j]/(sd[i]*sd[j]),-1+1e-10,1-1e-10)
        val=multivariate_normal.cdf([t[i],t[j]],mean=[0.,0.],
              cov=[[1.,rho],[rho,1.]],maxpts=100000,abseps=1e-9,releps=1e-9)
        Pjoint[i,j]=Pjoint[j,i]=val
print("Analytic gate-probability quantiles:",np.quantile(prob,[0,.1,.25,.5,.75,.9,1]))
print("L row sums:",L.sum(axis=1))
SH=M.T@M+L.T@L
SM=M.T@M+.01*(L.T@L)
def regularized_metric(S0,P):
    H=S0*P+.03*np.diag(np.diag(S0))
    return (H+H.T)/2
Hhalf=SH*(.25*np.ones((128,128))+.25*np.eye(128))
Hind=regularized_metric(SH,Pind)
Hjoint=regularized_metric(SH,Pjoint)
Hmean=regularized_metric(SM,Pjoint)
Hdiag=np.diag(np.diag(SH))
def root(A,inverse=False):
    e,Q=np.linalg.eigh((A+A.T)/2)
    e=np.maximum(e,max(float(e.max()),1)*1e-12)
    return (Q*(1/np.sqrt(e) if inverse else np.sqrt(e)))@Q.T
def make(name,C,H):
    Cr,Ci=root(C),root(C,True)
    Hr,Hi=root(H),root(H,True)
    Z=Hr@W0@Cr
    left,s,right=np.linalg.svd(Z,full_matrices=False)
    U=(Hi@left[:,:32])*np.sqrt(s[:32])
    V=np.sqrt(s[:32])[:,None]*right[:32]@Ci
    path="/work/"+name+".npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    residual=np.sum(s[32:]**2)/np.sum(s**2)
    print(name,"weighted squared residual fraction",residual,
          "factor maxima",np.max(np.abs(U)),np.max(np.abs(V)))
    return path
specs=[
 ("plain_svd",np.eye(64),np.eye(128)),
 ("spatial_svd",Cs["spatial"],np.eye(128)),
 ("decoder_svd",Cs["decoder"],np.eye(128)),
 ("hybrid_svd",Cs["hybrid"],np.eye(128)),
 ("hybrid_diagonal",Cs["hybrid"],Hdiag),
 ("hybrid_half_heads",Cs["hybrid"],Hhalf),
 ("hybrid_marginal_heads",Cs["hybrid"],Hind),
 ("hybrid_joint_heads",Cs["hybrid"],Hjoint),
 ("hybrid_joint_mean",Cs["hybrid"],Hmean),
 ("spatial_joint_mean",Cs["spatial"],Hmean),
]
paths=[make(*spec) for spec in specs]
json.dump(paths,open("/work/candidates.json","w"))
np.savez("/work/design_stats.npz",Csp=Cs["spatial"],Cde=Cs["decoder"],
         Ch=Cs["hybrid"],Hmean=Hmean,Hjoint=Hjoint,Pjoint=Pjoint,prob=prob)
