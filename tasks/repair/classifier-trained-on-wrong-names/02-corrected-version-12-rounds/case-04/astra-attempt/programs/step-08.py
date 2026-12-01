# WHY: Construct the stated analytic repair using only weight statistics and decompositions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy()
B=np.c_[W["fc2_w"],W["fc2_b"]]
groups=[[0,5,6,9],[1,2,10,7],[3,8,11,4]]
missing=np.array([0,1,2,3,5,6,8,10,11])
live=np.array([4,7,9])

# Restore the zero-sum output gauge by placing the inferred missing-label
# suppression correction only on the labels that received no positive targets.
C=B.copy()
C[missing]-=B.sum(0)/len(missing)

# The leading two fc1 directions are strongly group-aligned (measured above).
ua,sa,va=np.linalg.svd(A,full_matrices=False)
G=np.array([C[g,:128].mean(0) for g in groups])
R=np.array([C[g[:3],:128].mean(0) for g in groups])
G-=G.mean(0);R-=R.mean(0)
G2=G@ua[:,:2]; R2=R@ua[:,:2]
alpha=float(1-np.sum(R2*G2)/np.sum(G2*G2))
alpha=float(np.clip(alpha,0,0.25))
M=W["mislabel_matrix"]
T=(1-alpha)*np.eye(12)+alpha*M.T
C=np.linalg.solve(T,C)

# A nonnegative weight-space mode: smoothed fc1 row sums, with smoothing
# set by row norms. This is a tensor statistic, not a network activation.
row_sum=A.sum(axis=1)
row_norm=np.linalg.norm(A,axis=1)
mode=0.5*(row_sum+np.sqrt(row_sum**2+4*row_norm**2))
mode/=np.linalg.norm(mode)
before=C.copy()
C[:,:128]-=np.outer(C[:,:128]@mode,mode)

# Bias drift is treated separately because it is not a hidden-feature direction.
C[missing,-1]-=C[missing,-1].mean()-C[live,-1].mean()
C-=C.mean(axis=0)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=(C-B).T.copy().astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_diagnostics.npz",alpha=np.array(alpha),mode=mode,
         repaired_head=C,pre_projection_head=before)

print("Estimated label-mixture coefficient",alpha)
print("Layer-one edit rank",np.linalg.matrix_rank(U1@V1.T))
print("Layer-two edit rank",np.linalg.matrix_rank(U2@V2.T))
print("Repaired row norms",np.linalg.norm(C[:,:128],axis=1))
print("Repaired biases",C[:,-1])
print("Projection component per class",before[:,:128]@mode)
print("Output singular values",np.linalg.svd(C,compute_uv=False))
print("Max tensor absolute values",np.max(np.abs(U1)),np.max(np.abs(V1)),
      np.max(np.abs(U2)),np.max(np.abs(V2)))
print("Output weight change norm",np.linalg.norm(C-B))
print("Fraction of within-missing contrast energy retained by the mode projection")
for g in groups:
    d0=before[g[:3],:128]-before[g[:3],:128].mean(0)
    d1=C[g[:3],:128]-C[g[:3],:128].mean(0)
    print(g[:3],np.linalg.norm(d1)**2/np.linalg.norm(d0)**2)
