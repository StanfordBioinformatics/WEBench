# WHY: Use folded-filter norm consistency to set two analytic prior parameters,
# then recompute camera/kernel operator matrices. No examples or network behavior are used.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve
S=np.load("/work/source_weights.npz")
P=np.load("/work/conv1_projection.npz")
K=S["conv1_w"].reshape(32,3,15)
coords=np.array([(i,j) for i in range(3) for j in range(5)])
d2=((coords[:,None,:]-coords[None,:,:])**2).sum(-1)
scales=np.geomspace(.4,24.,100)
Cs=np.exp(-d2[None,:,:]/(2*scales[:,None,None]**2))
# Precompute kernel quadratic forms, one per scale and colour covariance component.
diag=np.einsum("ica,sab,icb->si",K,Cs,K,optimize=True)
gray=np.einsum("ia,sab,ib->si",K.sum(1),Cs,K.sum(1),optimize=True)
def energy(theta):
    exponent,rho=theta
    ww=scales**(exponent-2); ww/=sum(ww)
    return ww@((1-rho)*diag+rho*gray)
def objective(theta):
    z=np.log(energy(theta))
    return np.mean((z-z.mean())**2)
res=minimize(objective,[3.,.95],bounds=[(2.,3.8),(.8,.99)],method="L-BFGS-B",
             options={"ftol":1e-13,"gtol":1e-9})
exponent,rho=res.x
print("norm-consistent prior exponent, RGB correlation:",res.x)
print("log energy spread:",np.sqrt(res.fun))
print("source kernel energies:",np.round(energy(res.x),4))
ww=scales**(exponent-2);ww/=ww.sum()
N=64; B=P["B"]; D=np.subtract.outer(np.arange(N),np.arange(N))
def selectors(k):
    E=np.zeros((k,N//2,N))
    for a in range(k):
        for r in range(N//2):
            u=2*r+a-k//2
            if 0<=u<N:E[a,r,u]=1
    return E
Eh,Ew=selectors(3),selectors(5);Fh,Fw=Eh@B,Ew@B
G=np.zeros((15,15));H=G.copy();Q=G.copy()
for s,w in zip(scales,ww):
    C=np.exp(-D**2/(2*s*s))
    def f(X,Y): return np.einsum("ari,ij,brj->ab",X,C,Y,optimize=True)
    G+=w*np.kron(f(Fh,Fh),f(Fw,Fw))
    H+=w*np.kron(f(Fh,Eh),f(Fw,Ew))
    Q+=w*np.kron(f(Eh,Eh),f(Ew,Ew))
G/=1024;H/=1024;Q/=1024
idx=np.arange(15).reshape(3,5)
perms=[idx.ravel(),idx[::-1,:].ravel(),idx[:,::-1].ravel(),idx[::-1,::-1].ravel()]
def sym(M): return sum(M[np.ix_(p,p)] for p in perms)/4
one=np.ones(15)
R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
def ip(A,M,C):return np.einsum("ica,ab,dc,idb->i",A,M,R,C,optimize=True)
e=ip(K,Q,K)
outm={}
for name,g,h in [("plain",G,H),("symmetric",sym(G),sym(H))]:
    T=solve(g,h,assume_a="pos")
    v=solve(g,one,assume_a="pos")
    T+=np.outer(v,(one-one@T))/(one@v)
    A=K@T.T
    outm[name]=T
    vv=ip(A,G,A);cc=ip(A,H,K)
    print(name,"relative operator error",sum(e+vv-2*cc)/sum(e),
          "weight norm ratio",np.linalg.norm(A)/np.linalg.norm(K),
          "RMS ratio",np.sqrt(sum(vv)/sum(e)))
    print("RMS-restoring channel gains",np.round(np.sqrt(e/vv),3))
    out={k:S[k].copy() for k in S.files};out["conv1_w"]=A.reshape(32,3,3,5)
    np.savez("/work/prior_"+name+".npz",**out)
np.savez("/work/refined_prior.npz",exponent=exponent,rho=rho,scales=scales,weights=ww,
         G=G,H=H,Q=Q,**outm)
