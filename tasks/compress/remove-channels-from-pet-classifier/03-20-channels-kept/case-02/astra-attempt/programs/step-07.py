# WHY: Compare algebraic residuals under different fixed weight metrics and inspect neighboring-layer weight geometry; no network is run.
import numpy as np
from scipy.special import ndtr, gammaln
S=np.load("/work/tensor_setup.npz"); T=np.load("/work/offset_best.npz")
U=S["U"]; F=S["F"]; V=T["V"]; B=T["B"]; gam=S["gam"]; bet=S["bet"]
def coeff(t,N=16):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    he=[np.ones_like(t),-t]
    for j in range(1,N): he.append(-t*he[-1]-j*he[-2])
    return np.array([ndtr(t)]+[phi*he[n-2]*np.exp(-.5*gammaln(n+1)) for n in range(2,N+1)])
cs=coeff(bet/gam)*gam[None,:]; ct=coeff(T["t"])
P=U@V.T; Q=V@V.T; R=U@U.T
for name,L in [("unweighted fc1",np.eye(128)),("classifier metric",S["L"])]:
    norms=[]; residuals=[]
    for p,(a,c) in enumerate(zip(cs,ct),1):
        Z=L@(F*a[None,:]); Y=L@(B*c[None,:])
        n=np.sum((Z.T@Z)*R**p)
        e=n-2*np.sum((Z.T@Y)*P**p)+np.sum((Y.T@Y)*Q**p)
        norms.append(n); residuals.append(e)
    print(name,"source normsq",sum(norms),"residual",sum(residuals),
          "degree1 relative",residuals[0]/norms[0],
          "degree2 relative",residuals[1]/norms[1])
transform=np.linalg.solve(U.T,V.T).T
db=F@S["mu"]-B@T["mut"]
print("fc1 bias correction norm/range",np.linalg.norm(db),db.min(),db.max())
print("offsets",np.round(T["t"],3))
# Alternative metrics below are constructed solely as bilinear products of adjacent weights.
A=S["A"].reshape(128,128,7)
W5=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,-1)
R5=W5@W5.T
R5=R5/np.sqrt(np.outer(np.diag(R5),np.diag(R5)))
g5=np.asarray(W["bn5_gamma"],dtype=np.float64)
H5=(.6*R5+.4*np.eye(128))*np.outer(g5,g5)
tap=.6**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
metrics={}
for name,H,J in [("tap-smoothed",np.eye(128),tap),
                 ("conv5-induced",H5,np.eye(7)),
                 ("both",H5,tap)]:
    G=np.einsum("oik,ij,kl,pjl->op",A,H,J,A,optimize=True)
    Rm=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    metrics[name]=Rm
    off=~np.eye(128,dtype=bool)
    sig=np.sqrt(np.diag(transform@Rm@transform.T))
    print(name,"Gram entry correlation with base",np.corrcoef(R[off],Rm[off])[0,1],
          "compressed row norm quantiles",np.percentile(sig,[0,25,50,75,100]))
np.savez("/work/adjacent_metrics.npz",**metrics)
