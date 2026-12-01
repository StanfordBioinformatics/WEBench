# WHY: Construct an analytic common-drift repair from weight statistics and inspect only its weight-space effects.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/original.npz"); A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]; T=[3,2,5]; N=[0,1,4,6,7,8,9,10,11]
ns=[[i for i in g if i!=t] for g,t in zip(groups,T)]
t=B[T].mean(0); tc=t-t.mean()
k=np.dot(tc,A.mean(1)-A.mean())/np.dot(tc,tc)
kb=np.dot(tc,a-a.mean())/np.dot(tc,tc)
Ap=A-k*tc[:,None]; ap=a-kb*tc
Bp=B.copy(); bp=b.copy()
Bp[N]-=B[N].mean(0); bp[N]-=b[N].mean()
U1=np.zeros((128,12)); V1=np.zeros((129,12))
U1[:,0]=-tc; V1[:,0]=np.r_[np.full(128,k),kb]
U2=np.zeros((12,12)); V2=np.zeros((129,12))
U2[N,0]=-1.; V2[:,0]=np.r_[B[N].mean(0),b[N].mean()]
np.savez("/work/common_drift.npz",U1=U1,V1=V1,U2=U2,V2=V2)
print("A drift coefficients weight,bias",k,kb)
print("edit norms A/B",np.linalg.norm(np.c_[Ap-A,ap-a]),np.linalg.norm(np.c_[Bp-B,bp-b]))
print("A before/after top singulars",np.linalg.svd(A,compute_uv=False)[:12],np.linalg.svd(Ap,compute_uv=False)[:12])
print("Amean before/after std",A.mean(1).std(),Ap.mean(1).std())
print("B repaired row means",Bp.mean(1))
print("B repaired row norms",np.linalg.norm(Bp,axis=1))
print("B repaired biases",bp)
for aname,AA in [("original A",A),("corrected A",Ap)]:
    D=np.array([Bp[tg]-Bp[ng].mean(0) for tg,ng in zip(T,ns)])
    E=np.concatenate([Bp[ng]-Bp[ng].mean(0) for ng in ns])
    G=np.array([Bp[g].mean(0)-Bp.mean(0) for g in groups])
    print(aname)
    print("D B norm squared",np.sum(D**2,axis=1))
    print("D*A norm squared",np.sum((D@AA)**2,axis=1))
    print("D*A column means",(D@AA).mean(1))
    print("D common*A column mean",(D.mean(0)@AA).mean())
    print("expected D*A squared from N contrasts",[2*np.mean(np.sum(((Bp[ng]-Bp[ng].mean(0))@AA)**2,axis=1)) for ng in ns])
    print("D-group shared coefficient",np.sum((D@AA)*(G@AA))/np.sum((G@AA)**2))
    print("D-group Euclidean coefficient",np.sum(D*G)/np.sum(G**2))
    print("D common squared, expected from N contrasts",np.sum(D.mean(0)**2),2*np.sum(E**2)/27)
print("fc1 means most shifted columns (hidden units)")
ix=np.argsort(abs(k*tc))[-16:]
print(np.c_[ix,A.mean(1)[ix],Ap.mean(1)[ix],t[ix]])
