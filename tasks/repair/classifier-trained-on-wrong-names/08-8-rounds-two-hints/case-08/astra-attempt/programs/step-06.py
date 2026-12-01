# WHY: Construct the stated low-rank repair and verify its algebraic invariants using weights only.
import numpy as np
A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"],dtype=np.float64)
lost=(M.sum(axis=1)>0)
kept=~lost

# fc1: remove the row-constant weight component and its corresponding
# bias shift. The observed bias/row-mean regression was approximately 1.14.
row_mean=A.mean(axis=1)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-row_mean
V1[:,0]=1.0

# fc2: subtract the shared relabelled-row component, including its bias.
# Retain all pairwise differences within that cohort.
Baug=np.column_stack((B,b))
shared=Baug[lost].mean(axis=0)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-lost.astype(np.float64)
V2[:,0]=shared

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
Anew=np.column_stack((A,a))+D1
Bnew=Baug+D2
ids=np.flatnonzero(lost)
pair_error=max(np.max(np.abs((Bnew[i]-Bnew[j])-(Baug[i]-Baug[j])))
               for i in ids for j in ids)
print("construction-and-invariants")
print("edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("max absolute repaired fc1 weight-row mean:",np.max(np.abs(Anew[:,:128].mean(axis=1))))
print("max absolute repaired lost-cohort mean:",np.max(np.abs(Bnew[lost].mean(axis=0))))
print("max change in recipient fc2 rows:",np.max(np.abs(Bnew[kept]-Baug[kept])))
print("max lost-class pairwise difference error:",pair_error)
with np.load("/work/answer.npz") as z:
    print("schema:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print("submitted numbers:",sum(z[k].size for k in z.files))
    print("all finite:",all(np.isfinite(z[k]).all() for k in z.files))
