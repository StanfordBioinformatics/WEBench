# WHY: Build diagnostic-only covariance leave-block-out versions of the same
# fixed analytic design. The submitted answer is not modified or tuned.
import numpy as np, hashlib, json
Z=np.load("/work/source_arrays.npz")
A=Z["W"]; X=Z["X_cal"]
T=np.vstack([Z["M"],Z["L"]]); G=T.T@T
H=G+np.diag(np.diag(G))
ev,Q=np.linalg.eigh(H)
Hs=(Q*np.sqrt(ev))@Q.T
Hi=(Q/np.sqrt(ev))@Q.T
answer_hash=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
diagnostics=[]
for fold in range(4):
    keep=np.ones(64,dtype=bool); keep[16*fold:16*fold+16]=False
    Xsub=X[keep]
    m=Xsub.mean(0)
    C0=(Xsub-m).T@(Xsub-m)/len(Xsub)
    C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
    C+=1e-4*np.trace(C0)/64*np.eye(64)
    ev,Q=np.linalg.eigh(C)
    Cs=(Q*np.sqrt(ev))@Q.T
    B=Hs@A@Cs
    p=Hs@(A@m); p/=np.linalg.norm(p)
    Br=B-np.outer(p,p@B)
    Qr=np.linalg.svd(Br,full_matrices=False)[0][:,:23]
    Q=np.linalg.qr(np.column_stack([p,Qr]))[0]
    U=Hi@Q; V=Q.T@Hs@A
    sc=np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
    U*=sc; V/=sc[:,None]
    np.savez(f"/work/stability{fold}.npz",U=U,V=V)
    E=A-U@V
    Ct=X[~keep].T@X[~keep]/16
    diagnostic=float(np.trace(H@E@Ct@E.T))
    diagnostics.append(diagnostic)
    print("Fold",fold,"held-out covariance-weight residual",diagnostic)
print("Mean held-out weight residual:",np.mean(diagnostics))
json.dump({"answer_sha256":answer_hash,"factors_frozen":True},
          open("/work/frozen_answer.json","w"),indent=2)
