# WHY: Derive an affine calibration analytically from posterior moments; its loss is reading-reconstruction error, not network behavior.
import numpy as np
D=np.load("/work/inputs.npz"); M=np.load("/work/moments.npz")
Q=np.load("/work/posterior_samples.npz")
C=M["C"]; mu=D["mu"]; P=D["P"]
pairs=D["planes"].astype(int)
angles=Q["angles"]; logs=Q["logs"]; beta=Q["beta"]; w=Q["weight"]
N=len(w)
EA=np.zeros((12,12)); EB=np.zeros((12,12)); Et=np.zeros(12)
Ett=np.zeros((12,12)); EACA=np.zeros((12,12)); EBinvt=np.zeros(12)
# Independent sample subsets provide a Monte Carlo stability diagnostic.
chunk_sums=[]
for part in range(4):
    ea=np.zeros((12,12)); eb=np.zeros((12,12)); et=np.zeros(12)
    ett=np.zeros((12,12)); eaca=np.zeros((12,12)); ebt=np.zeros(12); total=0.
    for st in range(part*N//4,(part+1)*N//4,4096):
        en=min(st+4096,(part+1)*N//4); k=en-st
        A=np.zeros((k,12,12)); B=np.zeros_like(A)
        for b,(i,j) in enumerate(pairs):
            t=angles[st:en,b]; g=np.exp(logs[st:en,b])
            cc=np.cos(t); ss=np.sin(t)
            A[:,i,i]=g*cc; A[:,i,j]=-g*ss
            A[:,j,i]=g*ss; A[:,j,j]=g*cc
            B[:,i,i]=cc/g; B[:,i,j]=ss/g
            B[:,j,i]=-ss/g; B[:,j,j]=cc/g
        loc=np.einsum("nij,j->ni",A,mu)+beta[st:en]
        ww=w[st:en]
        ea+=np.einsum("n,nij->ij",ww,A)
        eb+=np.einsum("n,nij->ij",ww,B)
        et+=ww@loc
        ett+=np.einsum("n,ni,nj->ij",ww,loc,loc)
        eaca+=np.einsum("n,nij->ij",ww,A@C@A.transpose(0,2,1))
        ebt+=np.einsum("n,nij,nj->i",ww,B,loc)
        total+=ww.sum()
    EA+=ea; EB+=eb; Et+=et; Ett+=ett; EACA+=eaca; EBinvt+=ebt
    chunk_sums.append((ea/total,et/total,ett/total,eaca/total))
Vt=Ett-np.outer(Et,Et)
V=EACA+Vt
ZX=P@C@EA.T
J=np.linalg.solve(V,ZX.T).T
R=np.eye(12)-J@ZX.T
R=(R+R.T)/2
np.set_printoptions(precision=5,suppress=True)
print("Posterior mean new-sensor population mean",Et)
print("Source-reading residual variance, standardized",np.diag(R))
print("Residual eigenvalues",np.linalg.eigvalsh(R))
print("Calibration matrix singular values",np.linalg.svd(J,compute_uv=False))
F=D["W1"]
print("First-layer affine residual variance (weight calculation)",np.diag(F@R@F.T))
K=D["W3"]@D["W2"]@D["W1"]
print("Linear-weight-path unexplained variance fraction",
      np.trace(K@R@K.T)/np.trace(K@K.T))
for p,(ea,et,ett,eaca) in enumerate(chunk_sums):
    vv=eaca+ett-np.outer(et,et)
    jj=np.linalg.solve(vv,(P@C@ea.T).T).T
    print("MC subset",p,"mean deviation",np.linalg.norm(et-Et),"matrix deviation",np.linalg.norm(jj-J))
# Build the affine conditional-mean design; no network has been executed.
out={k:D[k].copy() for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=Et
out["P"]=J
np.savez("/work/affine_mmse.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/calibration_moments.npz",EA=EA,EB=EB,Et=Et,Ett=Ett,
         EACA=EACA,EBinvt=EBinvt,Vt=Vt,V=V,J=J,R=R)
print("Saved provisional affine design.")
