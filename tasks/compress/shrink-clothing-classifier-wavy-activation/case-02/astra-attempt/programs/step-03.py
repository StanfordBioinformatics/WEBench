# WHY: Complete the candidate set before behavioral evaluation. The multiscale
# metric is an inverse grid-Laplacian acting on weight columns, not image data.
import numpy as np, json
from scipy.linalg import eigh
from scipy.fft import dct
from pathlib import Path
w=np.load("/work/source_weights.npz")
W1,W2,W3,b1,b2=(w[k] for k in ["W1","W2","W3","b1","b2"])
I=np.eye(128)
C=W3-W3.mean(axis=0,keepdims=True)
Q=C.T@C
D=np.diag(np.diag(Q))
U=dct(np.eye(28),type=2,norm="ortho",axis=0).T
lam=4*np.sin(np.pi*np.arange(28)/56)**2
eig=1/(lam[:,None]+lam[None,:]+(np.pi/14)**2)
F=np.kron(U,U)
K=(F*eig.reshape(-1))@F.T
d=np.sqrt(np.diag(K))
K=K/d[:,None]/d[None,:]
H=W1@K@W1.T+.5*I
def root(H):
    e,u=eigh((H+H.T)*.5)
    e=np.maximum(e,1e-12)
    return (u*np.sqrt(e))@u.T, (u/np.sqrt(e))@u.T
records=json.loads(Path("/work/designs.json").read_text())
for name,G in [("multiscale_readout",Q),("multiscale_sensitivity",Q+.5*D)]:
    S,Si=root(H)
    T,_=root(G)
    _,s,Vt=np.linalg.svd(T@W2@S,full_matrices=False)
    V=Vt[:8].T
    A=W2@S@V
    B=V.T@Si
    bp=b2+(W2-A@B)@(b1+1)
    p="/work/"+name+".npz"
    np.savez(p,A=A,B=B,b2p=bp)
    records.append({"name":name,"path":p,
        "weighted_residual_fraction":float(np.sum(s[8:]**2)/np.sum(s**2)),
        "W2_residual":float(np.linalg.norm(W2-A@B)),
        "centered_readout_residual":float(np.linalg.norm(C@(W2-A@B)))})
for original in ["readout","smooth_readout"]:
    c=np.load("/work/"+original+".npz")
    name=original+"_unshifted"
    p="/work/"+name+".npz"
    np.savez(p,A=c["A"],B=c["B"],b2p=b2.copy())
    records.append({"name":name,"path":p})
Path("/work/designs.json").write_text(json.dumps(records,indent=2))
Path("/work/designs_frozen.txt").write_text(
    "Fourteen candidates constructed solely from weights and fixed matrix metrics, before EXECUTE.\n")
for r in records[-4:]:
    print(r)
