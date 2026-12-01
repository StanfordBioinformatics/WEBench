# WHY: Build the final second-layer weight correction from composed convolution coefficients, with padding invariants and fixed regularization.
# This is weight-only operator matching; no network behavior is used to choose weights.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
first=np.load("/work/stage1_bounded.npz")
S=np.load("/work/stage1_design.npz")["S"]
L=np.linalg.cholesky(S)
B=m["B"];N=64
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
def selectors(offset2,offset1):
    arr=np.zeros((len(offset2),len(offset1),16,64))
    for ai,a in enumerate(offset2):
        for ri,r in enumerate(offset1):
            for p in range(16):
                q=2*p+a;j=2*q+r
                if 0<=q<32 and 0<=j<64:
                    arr[ai,ri,p,j]=1
    return arr.reshape(-1,16,64)
Ey=selectors(np.arange(-2,3),np.arange(-1,2))
Ex=selectors(np.arange(-1,2),np.arange(-2,3))
def axis_gram(E,A,shape):
    return (np.einsum("api,ij,bpj->ab",E,A,E,optimize=True)/16).reshape(shape)
K0=np.einsum("ci,ocrs->oirs",L,d["conv1_w"])
K=np.einsum("ci,ocrs->oirs",L,first["conv1_w"])
metrics={name:np.zeros((32,15,15)) for name in ["G","T","U"]}
for ell,wt in zip(m["scales"],m["weights"]):
    C=np.exp(-.5*(delta/ell)**2)
    for name,M in [("G",B@C@B.T),("T",B@C),("U",C)]:
        Y=axis_gram(Ey,M,(5,3,5,3))
        X=axis_gram(Ex,M,(3,5,3,5))
        left=K0 if name=="U" else K
        right=K if name=="G" else K0
        metrics[name]+=wt*np.einsum(
            "cirs,citu,arbt,kslu->cakbl",left,right,Y,X,optimize=True).reshape(32,15,15)
G,T,U=metrics["G"],metrics["T"],metrics["U"]
ymasks=[np.array([1.,1,0,0,0]),np.array([0.,0,1,1,0]),np.array([0.,0,0,0,1])]
xmasks=[np.array([1.,0,0]),np.array([0.,1,1])]
A=np.array([np.outer(y,x).ravel() for y in ymasks for x in xmasks])
maps=[]
alpha=.03
for c in range(32):
    ridge=alpha*np.trace(G[c])/15
    H=G[c]+ridge*np.eye(15)
    R=solve(H,T[c]+ridge*np.eye(15),assume_a="pos")
    V=solve(H,A.T,assume_a="pos")
    R+=V@solve(A@V,A-A@R,assume_a="pos")
    maps.append(R)
maps=np.array(maps)
W2=d["conv2_w"].reshape(64,32,15)
V2=np.einsum("cji,oci->ocj",maps,W2)
def en(X,M,Y=None):
    if Y is None:Y=X
    return np.einsum("oci,cij,ocj->",X,M,Y,optimize=True)
E0=en(W2,U)
before=en(W2,G)+E0-2*en(W2,T)
after=en(V2,G)+E0-2*en(V2,T,W2)
print("second-layer path coefficient relative error, before/after:",
      np.sqrt(before/E0),np.sqrt(after/E0))
print("conv2 coefficient norm ratio:",np.linalg.norm(V2)/np.linalg.norm(W2))
print("conv2 relative coefficient change:",np.linalg.norm(V2-W2)/np.linalg.norm(W2))
print("conv2 padding-sum maximum error:",np.max(np.abs(V2@A.T-W2@A.T)))
out={name:first[name].astype(np.float64) for name in first.files}
out["conv2_w"]=V2.reshape(64,32,5,3).astype(np.float64)
assert len(out)==17
assert all(np.isfinite(x).all() and np.max(np.abs(x))<=1e6 for x in out.values())
np.savez("/work/answer.npz",**out)
np.savez("/work/final_stage2_design.npz",maps=maps,A=A,**metrics)
print("Saved /work/answer.npz")
print("Changed arrays:",[name for name in out if not np.array_equal(out[name],d[name])])
print("Largest absolute coefficient:",max(float(np.abs(x).max()) for x in out.values()))
