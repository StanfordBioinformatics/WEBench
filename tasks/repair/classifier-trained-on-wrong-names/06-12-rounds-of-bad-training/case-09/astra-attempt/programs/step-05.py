# WHY: Analyze low-rank cross-layer corrections inferred solely from the source and reconstructed classifier weights.
import numpy as np
z=np.load("/work/weights.npz")
geom=np.load("/work/geometry.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
C=geom["C"].copy()
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
targets=[1,9,10]
for g,t,p in zip(groups,targets,geom["models"]):
    a=[i for i in g if i!=t]
    C[t]=p[2]*C[t]+p[3]*C[a].mean(0)
C-=C.mean(0)
S=B[:,:128]-B[:,:128].mean(0)
T=C[:,:128]
# A transpose-code change is a rank-at-most-four edit before numerical rounding.
delta=(T-S).T @ np.linalg.pinv(S.T) @ A
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("restored output gram\n",C@C.T)
print("restored norms",np.linalg.norm(C,axis=1))
print("delta singular spectrum",np.linalg.svd(delta,compute_uv=False)[:16])
print("A, delta norms",np.linalg.norm(A),np.linalg.norm(delta))
print("delta diagonal in original PC frame",np.diag(u.T@delta@v.T)[:16])
print("delta row-mean correlation with A",np.corrcoef(A[:,:128].mean(1),delta[:,:128].mean(1))[0,1])
print("A mean, delta mean",A[:,:128].mean(),delta[:,:128].mean())
print("A bias norm, delta bias norm",np.linalg.norm(A[:,-1]),np.linalg.norm(delta[:,-1]))
for eta in [0,.25,.5,1.]:
    AA=A+eta*delta
    print("eta",eta,"spectrum",np.linalg.svd(AA,compute_uv=False)[:12],
          "rowmean range",np.min(AA[:,:128].mean(1)),np.max(AA[:,:128].mean(1)))
# Group output contrast directions provide a second, simpler low-rank damping design.
G=np.array([C[g,:128].mean(0) for g in groups])
ug,sg,vg=np.linalg.svd(G,full_matrices=False)
Q=vg[:2].T
dg=-Q@(Q.T@A)
print("group-component norm",np.linalg.norm(dg))
print("group component diagonal in A-PC frame",np.diag(u.T@dg@v.T)[:16])
print("group vs transpose-code edit cosine",np.sum(delta*dg)/np.linalg.norm(delta)/np.linalg.norm(dg))
np.savez("/work/reconstruction.npz",C=C,delta=delta,group_delta=dg)
