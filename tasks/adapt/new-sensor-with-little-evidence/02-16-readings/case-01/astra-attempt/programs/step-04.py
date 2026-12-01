# WHY: Construct an uncertainty-aware affine sensor correction from posterior moments.
# This is linear minimum-mean-square reconstruction of original coordinates, not behavioral fitting.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
T=np.load("/work/transform_posterior.npz")
C=M["C"]; mu=D["mu"]; P=D["P"]; pairs=D["planes"].astype(int)
angles,logs,beta,w=(T[k] for k in ("angles","logs","beta","weights"))
N=len(w)
EA=np.zeros((12,12)); EB=np.zeros((12,12)); EBbeta=np.zeros(12)
Eq=np.zeros(12); Eqq=np.zeros((12,12)); EACA=np.zeros((12,12))
for st in range(0,N,10000):
    en=min(st+10000,N); nn=en-st
    A=np.zeros((nn,12,12)); B=np.zeros_like(A)
    for k,(i,j) in enumerate(pairs):
        a=angles[st:en,k]; g=np.exp(logs[st:en,k])
        c,s=np.cos(a),np.sin(a)
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s; A[:,j,i]=g*s
        B[:,i,i]=B[:,j,j]=c/g
        B[:,i,j]=s/g; B[:,j,i]=-s/g
    ww=w[st:en]
    q=np.einsum("nij,j->ni",A,mu)+beta[st:en]
    EA+=np.einsum("n,nij->ij",ww,A)
    EB+=np.einsum("n,nij->ij",ww,B)
    EBbeta+=np.einsum("n,nij,nj->i",ww,B,beta[st:en])
    Eq+=ww@q
    Eqq+=np.einsum("n,ni,nj->ij",ww,q,q)
    EACA+=np.einsum("n,nij->ij",ww,(A@C)@A.transpose(0,2,1))
Vmean=Eqq-np.outer(Eq,Eq)
V=EACA+Vmean
K=P@C@EA.T
Pnew=np.linalg.solve(V,K.T).T
R=np.eye(12)-Pnew@K.T
R=(R+R.T)/2
out={k:np.array(D[k],dtype=np.float64,copy=True)
     for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
out["mu"]=Eq.astype(np.float64)
out["P"]=Pnew.astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/lmmse_candidate.npz",**out)

# Also record the posterior-mean inverse formula for an analytic risk comparison only.
Linv=P@EB
muinv=np.linalg.solve(EB,EBbeta+mu)
bias=Linv@(Eq-muinv)
Rinv=(np.eye(12)-Linv@K.T-K@Linv.T+Linv@V@Linv.T+np.outer(bias,bias))
np.savez("/work/posterior_moments.npz",EA=EA,EB=EB,EBbeta=EBbeta,
         sensor_mean=Eq,Vmean=Vmean,EACA=EACA,V=V,K=K,R=R,Rinv=Rinv)
np.set_printoptions(precision=6,suppress=True)
print("New sensor mean estimate:",Eq)
print("Posterior uncertainty of sensor mean, sd:",np.sqrt(np.diag(Vmean)))
print("LMMSE normalized reconstruction error eigenvalues:",np.linalg.eigvalsh(R))
print("Normalized-coordinate total MSE: LMMSE",np.trace(R),
      "posterior-mean inverse",np.trace(Rinv))
G=D["W1"].T@D["W1"]
print("W1-weighted reconstruction MSE: LMMSE",np.trace(G@R),
      "posterior-mean inverse",np.trace(G@Rinv))
print("Per-row linear uncertainty variance:",np.einsum("ij,jk,ik->i",D["W1"],R,D["W1"]))
print("Correction singular values:",np.linalg.svd(Pnew,compute_uv=False))
print("Layer arrays unchanged:",all(np.array_equal(out[k],D[k]) for k in ("W1","b1","W2","b2","W3","b3")))
print("File:", "/work/answer.npz", "all finite and within bounds:",
      all(np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in out.values()))
