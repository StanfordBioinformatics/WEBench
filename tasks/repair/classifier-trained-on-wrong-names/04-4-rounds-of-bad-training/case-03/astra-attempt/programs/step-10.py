# WHY: Check the healthy-trunk covariance reference specifically along intact and recipient-associated head-weight directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/shared_repair.npz");A=Z["A"][:,:128];B=Z["B"][:,:128]
F=W["conv6_w"].reshape(128,-1);G=F@F.T;H=A.T@A
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
lost=np.concatenate([B[g[1:]]-B[g[1:]].mean(0) for g in groups])
grp=np.stack([B[g].mean(0) for g in groups]);grp-=grp.mean(0)
rec=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in groups])
for name,X in [("intact lost contrasts",lost@A),("between groups",grp@A),("recipient contrasts",rec@A)]:
    u,s,vt=np.linalg.svd(X,full_matrices=False)
    rank=np.sum(s>1e-8);E=vt[:rank].T
    ratios=np.diag(E.T@H@E)/np.diag(E.T@G@E)
    print(name,"dim",rank,"H/G ratios",ratios,"trace ratio",np.trace(E.T@H@E)/np.trace(E.T@G@E))
    print("within-space Gram correlation",np.corrcoef((E.T@H@E).ravel(),(E.T@G@E).ravel())[0,1])
# Compare corrected fc1 to the trunk in its leading feature modes.
vals,V=np.linalg.eigh(G)
E=V[:,-12:][:,::-1]
print("conv6 leading-mode fc1/G energy ratios",np.diag(E.T@H@E)/vals[-12:][::-1])
print("conv6 leading-mode fc1 cross-coupling norm",np.linalg.norm(E.T@H@E-np.diag(np.diag(E.T@H@E))))
# Output covariance estimates in the raw and coupled metrics give a sensitivity range, not test accuracy.
for name,Ax in [("source",W["fc1_w"]),("shared-repaired",A)]:
    h=Ax.T@Ax
    off=~np.eye(128,dtype=bool)
    print(name,"offdiag Gram correlation",np.corrcoef(h[off],G[off])[0,1],
          "common-mode energy",h.sum()/128)
