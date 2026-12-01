# WHY: Construct and inspect a weight-only correction for shared suppression and group-level drift.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
groups=[[0,3,10],[4,7,9],[5,6,11]]
r=B[K,:128].mean(0); r-=r.mean()
m=A[:,:128].mean(1)
u=np.dot(r,m)/np.dot(r,r)*r
Ap=A-np.outer(u,np.ones(129))
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
# Estimate the retained shared contrast's signal fraction from unaffected within-group differences.
within=np.array([np.mean(np.sum((B[g,:128]-B[g,:128].mean(0))**2,axis=1)) for g in groups])
sigma2=1.5*within.mean()
alpha=np.clip((sigma2/4)/(r@r),0,1)
C[D,:128]-=alpha*r/3
C[K,:128]+=alpha*r
# A regularized incoming-weight metric emphasizes learned directions without discarding coefficient geometry.
X=Ap[:,:128]
Xc=X-X.mean(1,keepdims=True)
G=Xc@Xc.T + np.eye(128)*(np.sum(Xc*Xc)/128)
Delta=np.zeros_like(B)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("within-group residual energies",within,"estimated class variance",sigma2,"contrast retention",alpha)
print("fc1 correction norm",np.linalg.norm(Ap-A))
print("reconstructed output norms",np.linalg.norm(C[:,:128],axis=1))
for g,k in zip(groups,K):
    Y=C[g,:128]
    S=Y.mean(0)
    pair=((Y@G@Y.T).sum()-np.trace(Y@G@Y.T))/6
    present=C[k,:128]@G@S
    d=G@S
    correction=(present-pair)/(d@d)*d
    Delta[k,:128]=-correction
    print("recipient",k,"present/predicted group covariance",present,pair,
          "correction norm",np.linalg.norm(correction),
          "alignment with recipient",np.dot(correction,C[k,:128])/np.linalg.norm(correction)/np.linalg.norm(C[k,:128]))
for strength in [0,.5,.75,1]:
    Cp=C+strength*Delta
    print("group-correction strength",strength,
          "output norms",np.linalg.norm(Cp[:,:128],axis=1),
          "incoming-product norms",np.linalg.norm(Cp[:,:128]@Xc,axis=1),
          "row means",Cp[:,:128].mean(1))
np.savez("/work/proposed_components.npz", Ap=Ap, C=C, Delta=Delta, alpha=alpha, u=u)
