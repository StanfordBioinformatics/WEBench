# WHY: Measure only coefficient-space reconstruction errors and energies, including border subsets.
import numpy as np
S=np.load("/work/source_weights.npz")
P=np.load("/work/conv1_projection.npz")
K=S["conv1_w"].reshape(32,3,15)
A=np.load("/work/first_projection.npz")["conv1_w"].reshape(32,3,15)
G,H,Q=P["G"],P["H"],P["Q"]
R=.8*np.ones((3,3))+.2*np.eye(3)
def inner(X,M,Y):
    return np.einsum("ica,ab,dc,idb->i",X,M,R,Y,optimize=True)
e=inner(K,Q,K); v=inner(A,G,A); cross=inner(A,H,K)
v0=inner(K,G,K); c0=inner(K,H,K)
print("filter: original energy, old corr, projected corr, projected/source RMS")
for i in range(32):
    print(i, np.round([e[i],c0[i]/np.sqrt(e[i]*v0[i]),cross[i]/np.sqrt(e[i]*v[i]),np.sqrt(v[i]/e[i])],4))
print("Aggregate error, correlated RGB:", np.sum(e+v-2*cross)/sum(e))
print("conv1 transform of a central impulse:")
print(np.round(P["T"][:,7].reshape(3,5),3))
print("conv1 transform of constant kernel:")
print(np.round((P["T"]@np.ones(15)).reshape(3,5),3))
N=64; B=P["B"]; D=np.subtract.outer(np.arange(N),np.arange(N))
def sels(k,rr):
    E=np.zeros((k,len(rr),N))
    for a in range(k):
        for j,r in enumerate(rr):
            u=2*r+a-k//2
            if 0<=u<N:E[a,j,u]=1
    return E
def metrics(rh,rw):
    Eh,Ew=sels(3,rh),sels(5,rw)
    Fh,Fw=Eh@B,Ew@B
    G=np.zeros((15,15));H=G.copy();Q=G.copy()
    for s in P["scales"]:
        C=np.exp(-D**2/(2*s*s))
        def f(X,Y):return np.einsum("ari,ij,brj->ab",X,C,Y,optimize=True)
        G+=np.kron(f(Fh,Fh),f(Fw,Fw))
        H+=np.kron(f(Fh,Eh),f(Fw,Ew))
        Q+=np.kron(f(Eh,Eh),f(Ew,Ew))
    denom=len(rh)*len(rw)*len(P["scales"])
    G/=denom; H/=denom; Q/=denom
    e=inner(K,Q,K).sum(); v=inner(A,G,A).sum(); cross=inner(A,H,K).sum()
    return np.array([(e+v-2*cross)/e,np.sqrt(v/e),cross/np.sqrt(e*v)])
for name,rh,rw in [
    ("interior",range(4,28),range(4,28)),
    ("top",[0],range(4,28)),
    ("bottom",[31],range(4,28)),
    ("left",range(4,28),[0]),
    ("right",range(4,28),[31]),
    ("corner",[0],[0])]:
    print(name,"error, RMS ratio, correlation",np.round(metrics(rh,rw),4))
