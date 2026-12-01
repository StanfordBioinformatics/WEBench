# WHY: Audit spatial boundary risks and cross-filter operator covariances of the constructed design.
# These are weight/camera quadratic forms, not activations on images.
import numpy as np
S=np.load("/work/source_weights.npz")
A0=np.load("/work/two_layer_regularized.npz")
P=np.load("/work/refined_prior.npz")
B=np.load("/work/conv1_projection.npz")["B"]
K=S["conv1_w"].reshape(32,3,15)
A=A0["conv1_w"].reshape(32,3,15)
rho=float(P["rho"]); R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
D=np.subtract.outer(np.arange(64),np.arange(64))
def ip(X,M,Y):
    return np.einsum("ica,ab,dc,idb->i",X,M,R,Y,optimize=True)
def cov(X,M,Y):
    return np.einsum("ica,ab,dc,jdb->ij",X,M,R,Y,optimize=True)
Csrc=cov(K,P["Q"],K); Cnew=cov(A,P["G"],A)
print("Cross-filter covariance relative Frobenius discrepancy:",
      np.linalg.norm(Cnew-Csrc)/np.linalg.norm(Csrc))
def sel(k,rr):
    E=np.zeros((k,len(rr),64))
    for a in range(k):
        for j,r in enumerate(rr):
            t=2*r+a-k//2
            if 0<=t<64:E[a,j,t]=1
    return E
def matrices(rh,rw):
    Eh,Ew=sel(3,rh),sel(5,rw)
    Fh,Fw=Eh@B,Ew@B
    G=np.zeros((15,15));H=G.copy();Q=G.copy()
    for s,ww in zip(P["scales"],P["weights"]):
        C=np.exp(-D**2/(2*s*s))
        def f(X,Y):return np.einsum("ari,ij,brj->ab",X,C,Y,optimize=True)
        G+=ww*np.kron(f(Fh,Fh),f(Fw,Fw))
        H+=ww*np.kron(f(Fh,Eh),f(Fw,Ew))
        Q+=ww*np.kron(f(Eh,Eh),f(Ew,Ew))
    n=len(rh)*len(rw)
    return G/n,H/n,Q/n
saved={}
for name,rh,rw in [
    ("interior",range(4,28),range(4,28)),
    ("top",[0],range(4,28)),("bottom",[31],range(4,28)),
    ("left",range(4,28),[0]),("right",range(4,28),[31]),
    ("top_left",[0],[0]),("top_right",[0],[31]),
    ("bottom_left",[31],[0]),("bottom_right",[31],[31])]:
    G,H,Q=matrices(rh,rw)
    e=ip(K,Q,K);v=ip(A,G,A);c=ip(A,H,K)
    print(name,"rel_error, RMS ratio, correlation",
          np.round([(e+v-2*c).sum()/e.sum(),np.sqrt(v.sum()/e.sum()),c.sum()/np.sqrt(e.sum()*v.sum())],4),
          "per-filter RMS range",np.round([np.sqrt(v/e).min(),np.sqrt(v/e).max()],3))
    saved[name+"_G"]=G;saved[name+"_H"]=H;saved[name+"_Q"]=Q
np.savez("/work/boundary_metrics.npz",**saved)
