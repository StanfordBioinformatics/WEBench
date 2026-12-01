# WHY: Measure weight-space subspaces and group-selective rank structure to guide
# an analytic edit, without evaluating any network on an input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
C=W["conv6_w"].reshape(128,-1); cb=W["conv6_b"]
u,s,v=np.linalg.svd(A,full_matrices=False)
print("corr A row mean and each output row",np.array([np.corrcoef(A.mean(1),row)[0,1] for row in B]))
print("corr A bias and each output row",np.array([np.corrcoef(a,row)[0,1] for row in B]))
print("Amean regression against B weight rows")
D=np.column_stack([B.T,np.ones(128)])
for label,z in [("Amean", A.mean(1)),("Abias",a),("Anorm",np.linalg.norm(A,axis=1))]:
    co=np.linalg.lstsq(D,z,rcond=None)[0]
    print(label,co,"residual norm",np.linalg.norm(z-D@co), "original",np.linalg.norm(z-z.mean()))
print("A right PCs means",v[:20].mean(1))
print("A left PCs means",u[:,:20].mean(0))
print("C row norms",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("C row cos eigvals")
Cn=C/np.linalg.norm(C,axis=1)[:,None]
ev,Q=np.linalg.eigh(Cn@Cn.T); Q=Q[:,::-1]; ev=ev[::-1]
print(ev[:32])
print("overlaps A right top N with C row top N")
for n in [4,6,8,10,12,16,24,32]:
    print(n,np.linalg.svd(v[:n]@Q[:,:n],compute_uv=False),
          "C variance in A subspace", np.trace(v[:n]@(Cn@Cn.T)@v[:n].T))
print("row-centered A spectrum")
Ac=A-A.mean(1)[:,None]
print(np.linalg.svd(Ac,compute_uv=False)[:20])
print("group contrasts fc2 / fc1 left PCs")
Dg=np.stack([B[3]-B[[0,5,8]].mean(0),B[10]-B[[4,9,11]].mean(0)])
print(Dg@u[:,:16])
print("weight products Dg*A and Dg*a",np.linalg.norm(Dg@A,axis=1),Dg@a)
print("Amean cosine with group contrasts", Dg@A.mean(1)/np.linalg.norm(Dg,axis=1)/np.linalg.norm(A.mean(1)))
