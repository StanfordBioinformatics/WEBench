# WHY: Build a fixed library by weighted low-rank approximation of weight tensors only.
import numpy as np, json, os
from scipy.linalg import eigh
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
g=np.load("/work/weight_grams.npz")
M,C,b=w["W2"],w["W3"],w["b2"]
C=C-C.mean(axis=0,keepdims=True)
os.makedirs("/work/candidates",exist_ok=True)

def roots(G):
    e,U=eigh((G+G.T)/2)
    e=np.maximum(e, max(e.max(),1)*1e-10)
    return (U*np.sqrt(e))@U.T, (U/np.sqrt(e))@U.T

def left_metric(ell,kind="angular"):
    S,v=g[f"S{ell}"],g[f"v{ell}"]
    T=M@S@M.T
    sd=np.sqrt(np.maximum(np.diag(T),1e-12))
    rho=np.clip(T/np.outer(sd,sd),-1,1)
    P=.25+np.arcsin(rho)/(2*np.pi)
    Co=C.copy()
    if kind=="white":
        E,U=eigh(C@C.T)
        inv=np.where(E>1e-8,1/np.sqrt(np.maximum(E,1e-8)),0)
        Co=((U*inv)@U.T)@C
    if kind=="pair":
        # Normalize each class contrast by a weight-product quadratic norm.
        L=np.zeros((10,10))
        for i in range(10):
            for j in range(i):
                d=C[i]-C[j]
                H=np.outer(d,d)*P
                scale=max(np.sum(H*T),1e-8)
                q=np.zeros(10);q[i]=1;q[j]=-1
                L+=np.outer(q,q)/scale
        H=(C.T@L@C)*P
    elif kind=="independent":
        G=Co.T@Co
        H=.25*G+.25*np.diag(np.diag(G))
    elif kind=="oriented":
        # A PSD orientation metric from weight products and the row-norm direction.
        t=(M@v+b)/sd
        p=ndtr(t)
        a=np.sqrt(np.maximum(p*(1-p),0))
        P=np.outer(p,p)+np.outer(a,a)*(2/np.pi)*np.arcsin(rho)
        H=(Co.T@Co)*P
    else:
        H=(Co.T@Co)*P
    H=H/(np.trace(H)/128)
    return H+1e-7*np.eye(128)

def factor(R,H,rank=6,mat=M):
    L,Li=roots(H)
    Rr,Ri=roots(R)
    U,s,Vt=np.linalg.svd(L@mat@Rr,full_matrices=False)
    A=Li@U[:,:rank]*np.sqrt(s[:rank])
    B=(np.sqrt(s[:rank])[:,None]*Vt[:rank])@Ri
    return A,B

specs=[
 ("svd",None,None,None),
 ("linear_0",0,"Q","independent"),
 ("angular_K0",0,"K","angular"),
 ("angular_S0",0,"S","angular"),
 ("angular_K1",1,"K","angular"),
 ("angular_S1",1,"S","angular"),
 ("angular_K2",2,"K","angular"),
 ("angular_S2",2,"S","angular"),
 ("angular_K3",3,"K","angular"),
 ("angular_S3",3,"S","angular"),
 ("angular_K4",4,"K","angular"),
 ("angular_S4",4,"S","angular"),
 ("white_S2",2,"S","white"),
 ("white_S3",3,"S","white"),
 ("pair_S2",2,"S","pair"),
 ("pair_S3",3,"S","pair"),
 ("norm_S2",2,"S","angular"),
 ("norm_S3",3,"S","angular"),
 ("independent_S2",2,"S","independent"),
 ("protected_S3",3,"S","angular"),
 ("oriented_S1",1,"S","oriented"),
 ("oriented_S2",2,"S","oriented"),
 ("oriented_S3",3,"S","oriented"),
 ("oriented_S4",4,"S","oriented"),
]
manifest=[]
for idx,(name,ell,rkind,hkind) in enumerate(specs):
    if name=="svd":
        A,B=factor(np.eye(128),np.eye(128))
        bp=b.copy()
    else:
        R=g[f"{rkind}{ell}"]
        H=left_metric(ell,hkind)
        if name=="protected_S3":
            v=g["v3"]
            u=v/np.linalg.norm(v)
            P=np.eye(128)-np.outer(u,u)
            # Preserve this weight-derived direction exactly; use five residual factors.
            A5,B5=factor(P@R@P,H,rank=5,mat=M@P)
            B5=B5@P
            A=np.column_stack((M@u,A5))
            B=np.vstack((u,B5))
        else:
            A,B=factor(R,H)
        N=A@B
        bp=b.copy()
        if rkind=="S":
            bp+=(M-N)@g[f"v{ell}"]
        if name.startswith("norm_"):
            # Pure row-norm offset compensation in the same weight metric.
            ns=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",M,R,M),0))
            nc=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",N,R,N),0))
            bp+=np.sqrt(2/np.pi)*(ns-nc)
    path=f"/work/candidates/{idx:02d}_{name}.npz"
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b2p=bp.astype(np.float64))
    manifest.append(dict(index=idx,name=name,path=path,ell=ell,rkind=rkind,hkind=hkind))
    print(idx,name,"weight residual",round(float(np.linalg.norm(M-A@B)),4),
          "bias change",round(float(np.linalg.norm(bp-b)),4),
          "max coefficient",round(float(max(abs(A).max(),abs(B).max(),abs(bp).max())),4))
with open("/work/candidate_manifest.json","w") as f:json.dump(manifest,f,indent=2)
# Keep a valid provisional answer, not chosen using behavior.
import shutil
shutil.copyfile(manifest[22]["path"],"/work/answer.npz")
