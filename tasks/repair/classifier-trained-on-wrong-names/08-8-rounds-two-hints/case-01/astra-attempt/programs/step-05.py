# WHY: Construct rank-one corrections from the stated offset/shared-drift mechanism, using weights only.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"],dtype=np.float64)
affected=(M.sum(axis=1)>0)
recipients=(M.sum(axis=0)>0)

# Remove the dominant constant-per-row component of fc1.
# Keep fc1 biases: their original values are not separately identifiable.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-A.mean(axis=1)
V1[:128,0]=1.0

# Estimate the shared fc2 drift from all nine affected rows, including bias.
# Apply it equally to those rows, preserving every pairwise contrast among them.
Baug=np.column_stack((B,b))
shared=Baug[affected].mean(axis=0)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-affected.astype(np.float64)
V2[:,0]=shared

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
Anew=np.column_stack((A,a))+D1
Bnew=Baug+D2
ii=np.flatnonzero(affected)
contrast_error=max(np.max(np.abs((Bnew[i]-Bnew[j])-(Baug[i]-Baug[j])))
                   for i in ii for j in ii)
print("Saved /work/answer.npz")
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("fc1 maximum absolute repaired weight row mean:",np.abs(Anew[:,:128].mean(1)).max())
print("fc1 bias change:",np.max(np.abs(Anew[:,-1]-a)))
print("fc2 affected-row centroid norm:",np.linalg.norm(Bnew[affected].mean(0)))
print("fc2 recipient-row maximum change:",np.max(np.abs(Bnew[recipients]-Baug[recipients])))
print("fc2 affected pairwise weight-contrast error:",contrast_error)
print("Correction norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Submitted numbers:",U1.size+V1.size+U2.size+V2.size)
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2])
