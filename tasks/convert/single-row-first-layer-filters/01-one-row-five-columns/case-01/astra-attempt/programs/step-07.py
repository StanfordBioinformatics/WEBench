# WHY: Construct joint kernel-Gram approximations using eigendecomposition and Procrustes alignment, with no behavioral data.
import numpy as np
from scipy.linalg import block_diag, null_space
d=np.load("/work/source_weights.npz")
m=np.load("/work/kernel_metric.npz")
p=np.load("/work/projection_details.npz")
Q,C,ce=m["Q"],m["C"],m["ce"]
wf=np.einsum("ac,ocuv->oauv",Q,d["conv1_w"]).reshape(32,45)
line=np.flatnonzero(m["coords"][:,0]==0)
A=C[np.ix_(line,line)]
M=block_diag(*[z*C for z in ce])
K=block_diag(*[z*A for z in ce])
J=block_diag(*[z*C[:,line] for z in ce])
ev,U=np.linalg.eigh(K)
Ks=(U*np.sqrt(ev))@U.T
Ki=(U/np.sqrt(ev))@U.T
D=np.kron(np.eye(3),np.ones((5,1)))
N=null_space((Ki@D).T)
base=p["base"].reshape(32,15)
proj=p["proj"].reshape(32,15)
Tb=base@Ks
P=wf@J@Ki
Gs=wf@M@wf.T
Gp=proj@K@proj.T
idx=[4,5,6,24,28]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for strength in [.5,1.]:
    desired=(1-strength)*Gp+strength*Gs
    H=desired-Tb@Tb.T
    es,Us=np.linalg.eigh(H)
    order=np.argsort(es)[::-1][:12]
    B=Us[:,order]*np.sqrt(np.maximum(es[order],0))
    uu,ss,vv=np.linalg.svd(B.T@P@N)
    R=uu@vv
    T=Tb+B@R@N.T
    V=T@Ki
    G=V@K@V.T
    dots=np.einsum("oi,ij,oj->o",wf,J,V)
    cos=dots/np.sqrt(np.diag(Gs)*np.diag(G))
    out=np.einsum("ac,oav->ocv",Q,V.reshape(32,3,5))[:,:,None,:]
    print("\nstrength",strength)
    print("Gram relative difference",np.linalg.norm(G-Gs)/np.linalg.norm(Gs))
    print("mean metric squared filter difference",np.mean(np.diag(Gs)+np.diag(G)-2*dots))
    print("norm ratios",np.sqrt(np.diag(G)/np.diag(Gs)))
    print("kernel cosines",cos)
    print("maximum weight",np.max(np.abs(out)),"Frobenius norm",np.linalg.norm(out))
    print("vertical filter correlations", (G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))[np.ix_(idx,idx)])
    print("source vs target DC max error",
          np.max(np.abs(out.sum(axis=(2,3))-d["conv1_w"].sum(axis=(2,3)))))
    np.savez(f"/work/gram_{strength:.1f}_candidate.npz",
             conv1_w=out.astype(np.float64),conv1_b=d["conv1_b"].copy())
