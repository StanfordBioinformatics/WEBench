# WHY: Estimate a coupled, low-rank corruption model from head-weight moments and unaffected label contrasts only.
import numpy as np
D=np.load("/work/original.npz"); G=np.load("/work/geometry.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
Q=G["Q"]; d=G["d"]; groups=G["groups"]; T=[1,3,7]; S=[0,2,4,5,6,8,9,10,11]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
m=A.mean(1); mc=m-m.mean(); dc=d-d.mean()
C=Q@B
ref=C[[4,5,7,8,10,11]]
ref=ref-ref.mean(1,keepdims=True)
expected=(4/9)*np.mean(np.sum(ref**2,axis=1))
roots=np.roots([mc@mc,-2*(mc@dc),dc@dc-expected])
slope=float(min(roots))
shift=d.mean()+slope*mc
d0=d-shift
coef=(mc@d0)/(d0@d0)
u=coef*d0
s=np.full(12,-.25);s[T]=.75
Br=B-s[:,None]*shift[None,:]
br=b-s*(b[T].mean()-b[S].mean())
Ar=A-u[:,None]; ar=a-u
print("Reference contrast norm^2",np.mean(np.sum(ref**2,axis=1)))
print("Expected global contrast norm^2",expected,"observed",dc@dc)
print("B slope solutions",roots,"chosen",slope)
print("B shift mean/min/max/std",shift.mean(),shift.min(),shift.max(),shift.std())
print("A drift coefficient",coef,"A drift min/max/std",u.min(),u.max(),u.std())
print("Amean std source/repaired",m.std(),Ar.mean(1).std())
print("Edit norms A/a/B/b",np.linalg.norm(Ar-A),np.linalg.norm(ar-a),np.linalg.norm(Br-B),np.linalg.norm(br-b))
print("B repaired row means",Br.mean(1))
print("B repaired biases",br)
print("A singular values before/after",np.linalg.svd(A,compute_uv=False)[:12],np.linalg.svd(Ar,compute_uv=False)[:12])
for name,AA,BB in [("source",A,B),("B-only",A,Br),("coupled",Ar,Br)]:
    P=Q@BB@AA
    Pm=P.mean(1)
    Pc=P-Pm[:,None]
    coarse=Pc[1:3]
    V=np.linalg.svd(coarse,full_matrices=False)[2]
    print(name)
    print("within directions [sink1,erased pair,pair,sink3,pair,pair,sink7,pair,pair]")
    print("row means",Pm[3:])
    print("norms (after input-coordinate centering)",np.linalg.norm(Pc[3:],axis=1))
    print("fraction of centered squared norm in coarse group subspace",
          np.sum((Pc[3:]@V.T)**2,axis=1)/np.sum(Pc[3:]**2,axis=1))
    print("B coarse/within normalized Gram",
          (Q[1:3]@BB)@(Q[[3,6,9]]@BB).T/
          np.outer(np.linalg.norm(Q[1:3]@BB,axis=1),np.linalg.norm(Q[[3,6,9]]@BB,axis=1)))
np.savez("/work/moment_repair.npz",A=Ar,a=ar,B=Br,b=br,u=u,shift=shift,coef=coef,slope=slope)
