# WHY: Form finite-domain coefficient Gramians for the first two linear convolution operators.
# ReLUs are not evaluated or modeled, and no network inputs or activations are produced.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
S=np.load("/work/stage1_design.npz")["S"]
L=np.linalg.cholesky(S)
B=m["B"]; N=64
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
def selectors(offset2,offset1):
    arr=np.zeros((len(offset2),len(offset1),16,64))
    for ai,a in enumerate(offset2):
        for ri,r in enumerate(offset1):
            for p in range(16):
                q=2*p+a
                j=2*q+r
                if 0<=q<32 and 0<=j<64:
                    arr[ai,ri,p,j]=1
    return arr.reshape(-1,16,64)
Ey=selectors(np.arange(-2,3),np.arange(-1,2))
Ex=selectors(np.arange(-1,2),np.arange(-2,3))
def axis_gram(E,A,shape):
    return (np.einsum("api,ij,bpj->ab",E,A,E,optimize=True)/16).reshape(shape)
def color(K):
    return np.einsum("ci,ocrs->oirs",L,K)
K0=color(d["conv1_w"])
variants={tag:color(np.load("/work/stage1_"+tag+".npz")["conv1_w"]) for tag in ["dc","hp_norm"]}
metrics={tag:{name:np.zeros((32,15,15)) for name in ["G","T","U"]} for tag in variants}
for ell,weight in zip(m["scales"],m["weights"]):
    C=np.exp(-.5*(delta/ell)**2)
    for name,A in [("G",B@C@B.T),("T",B@C),("U",C)]:
        Y=axis_gram(Ey,A,(5,3,5,3))
        X=axis_gram(Ex,A,(3,5,3,5))
        for tag,K in variants.items():
            left=K0 if name=="U" else K
            right=K if name=="G" else K0
            metrics[tag][name]+=weight*np.einsum(
                "cirs,citu,arbt,kslu->cakbl",left,right,Y,X,optimize=True).reshape(32,15,15)
W2=d["conv2_w"].reshape(64,32,15)
def energy(A,M,B=None):
    if B is None: B=A
    return np.einsum("oci,cij,ocj->",A,M,B,optimize=True)
def make_map(G,T,alpha):
    R=[]
    for c in range(32):
        reg=alpha*np.trace(G[c])/15
        H=G[c]+reg*np.eye(15)
        r=solve(H,T[c]+reg*np.eye(15),assume_a="pos")
        v=solve(H,np.ones(15),assume_a="pos")
        r-=np.outer(v,(np.ones(15)@r-np.ones(15)))/v.sum()
        R.append(r)
    return np.array(R)
for tag,ms in metrics.items():
    G,T,U=ms["G"],ms["T"],ms["U"]
    np.savez("/work/stage2_metric_"+tag+".npz",**ms)
    E0=energy(W2,U)
    Ebase=energy(W2,G)+E0-2*energy(W2,T)
    print("\nstage1",tag,"second-layer path-weight error",np.sqrt(max(Ebase,0)/E0))
    print("ridge, coefficient norm ratio, relative coefficient change, path-weight error")
    for alpha in [0.,.001,.01,.03,.1,.3,1.]:
        R=make_map(G,T,alpha)
        V=np.einsum("cji,oci->ocj",R,W2)
        E=energy(V,G)+E0-2*energy(V,T,W2)
        print(alpha,np.round([np.linalg.norm(V)/np.linalg.norm(W2),
                   np.linalg.norm(V-W2)/np.linalg.norm(W2),
                   np.sqrt(max(E,0)/E0)],4))
