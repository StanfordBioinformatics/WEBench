# WHY: Derive a weight-only least-squares projection of inverse blur into conv1's fixed support.
# The covariance is an analytic, scale-mixture spatial prior; no images or activations are used.
import numpy as np
from scipy.linalg import solve
S=np.load("/work/source_weights.npz")
b=np.load("/work/cam_blur.npy")
N=64
B=np.zeros((N,N))
for i in range(N):
    for j,t in enumerate(range(-5,6)):
        u=i+t
        if u<0: u=-u
        if u>=N: u=2*N-2-u
        B[i,u]+=b[j]
def selectors(k):
    E=np.zeros((k,N//2,N))
    for a in range(k):
        for r in range(N//2):
            u=2*r+a-k//2
            if 0<=u<N: E[a,r,u]=1
    return E
Eh,Ew=selectors(3),selectors(5)
Fh,Fw=Eh@B,Ew@B
D=np.subtract.outer(np.arange(N),np.arange(N))
scales=np.geomspace(.35,24.,80)
G=np.zeros((15,15)); H=G.copy(); Q=G.copy()
for s in scales:
    C=np.exp(-D**2/(2*s*s))/len(scales)
    # Put the mixture weight in one axis only.
    C0=C*len(scales)
    def form(A,C,Z): return np.einsum("ari,ij,brj->ab",A,C,Z,optimize=True)
    gh=form(Fh,C,Fh); gw=form(Fw,C0,Fw)
    hh=form(Fh,C,Eh); hw=form(Fw,C0,Ew)
    qh=form(Eh,C,Eh); qw=form(Ew,C0,Ew)
    G+=np.kron(gh,gw)
    H+=np.kron(hh,hw)
    Q+=np.kron(qh,qw)
G/=1024; H/=1024; Q/=1024
T=solve(G,H,assume_a="pos")
K=S["conv1_w"].reshape(-1,15)
Kn=K@T.T
def report(A,label):
    err=np.einsum("ia,ab,ib->",A,G,A)-2*np.einsum("ia,ab,ib->",A,H,K)+np.einsum("ia,ab,ib->",K,Q,K)
    energy=np.einsum("ia,ab,ib->",K,Q,K)
    print(label,"relative squared operator error",err/energy,"weight norm ratio",np.linalg.norm(A)/np.linalg.norm(K),"max",abs(A).max())
report(K,"unchanged")
report(Kn,"projected")
print("projection singular values",np.linalg.svd(T,compute_uv=False))
print("DC transform",np.round(T.sum(0).reshape(3,5),4))
print("source and projected channel-DC norms",np.linalg.norm(K.sum(1)),np.linalg.norm(Kn.sum(1)))
np.savez("/work/conv1_projection.npz",G=G,H=H,Q=Q,T=T,B=B,scales=scales)
out={k:S[k].copy() for k in S.files}
out["conv1_w"]=Kn.reshape(32,3,3,5)
np.savez("/work/first_projection.npz",**out)
print("Saved /work/first_projection.npz")
