# WHY: Construct symmetry- and DC-constrained kernel transforms and inspect their coefficient-space properties.
import numpy as np
from scipy.linalg import solve
S=np.load("/work/source_weights.npz")
P=np.load("/work/conv1_projection.npz")
G,H,Q=[P[k] for k in ("G","H","Q")]
idx=np.arange(15).reshape(3,5)
perms=[idx.ravel(),idx[::-1,:].ravel(),idx[:,::-1].ravel(),idx[::-1,::-1].ravel()]
def sym(M):
    return sum(M[np.ix_(p,p)] for p in perms)/4
Gs,Hs,Qs=map(sym,(G,H,Q))
one=np.ones(15)
def make(G,H,dc):
    T=solve(G,H,assume_a="pos")
    if dc:
        v=solve(G,one,assume_a="pos")
        T+=np.outer(v,(one-one@T))/(one@v)
    return T
trans={"plain":P["T"],"sym":make(Gs,Hs,False),"dc":make(G,H,True),"sym_dc":make(Gs,Hs,True)}
K=S["conv1_w"].reshape(32,3,15)
R=.8*np.ones((3,3))+.2*np.eye(3)
def ip(A,M,C):return np.einsum("ica,ab,dc,idb->i",A,M,R,C,optimize=True)
e=ip(K,Q,K)
for name,T in trans.items():
    A=K@T.T
    v=ip(A,G,A); c=ip(A,H,K)
    print(name,"relative error",sum(e+v-2*c)/sum(e),"norm ratio",np.linalg.norm(A)/np.linalg.norm(K),
          "max coefficient",abs(A).max(),"RMS ratio",np.sqrt(sum(v)/sum(e)))
    print("central impulse transform\n",np.round(T[:,7].reshape(3,5),3))
np.savez("/work/conv1_transforms.npz",**trans,Gs=Gs,Hs=Hs,Qs=Qs)

# Compare source filter norms under several explicitly assumed spatial priors.
# This is not a fit to activations: each number is a quadratic form of supplied kernels.
coords=np.array([(i,j) for i in range(3) for j in range(5)])
dist2=((coords[:,None,:]-coords[None,:,:])**2).sum(-1)
scales=np.geomspace(.4,24.,100)
for exponent in [2.,2.2,2.4,2.6,2.8,3.,3.2]:
    ww=scales**(exponent-2); ww/=ww.sum()
    C=np.einsum("s,sab->ab",ww,np.exp(-dist2[None,:,:]/(2*scales[:,None,None]**2)))
    row=[]
    for rho in [.8,.9,.95]:
        R0=(1-rho)*np.eye(3)+rho*np.ones((3,3))
        energy=np.einsum("ica,ab,dc,idb->i",K,C,R0,K,optimize=True)
        logs=np.log(energy)
        row.append((rho,round(np.std(logs),3),np.round(np.quantile(energy,[.1,.5,.9]),3).tolist()))
    print("prior spectral exponent",exponent,"rho, log-norm spread, energy quantiles:",row)
