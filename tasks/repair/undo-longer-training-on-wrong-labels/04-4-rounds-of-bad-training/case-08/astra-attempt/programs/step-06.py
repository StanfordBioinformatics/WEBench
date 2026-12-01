# WHY: Encode the stated weight-only repair in the required low-rank factors and audit its numerical properties.
import numpy as np
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
R=np.load("/work/reconstruction_design.npz")["B"].copy()
N=[0,3,6,7]
groups=[[1,2,11,5],[4,8,10,9]]

# Protect the unaffected rows, group centroids, incoming row means/biases,
# and the two separately treated hidden coordinates.
protected=np.vstack([
    R[N,:128],
    R[groups[0],:128].mean(0),
    R[groups[1],:128].mean(0),
    A[:,:128].mean(1),
    A[:,-1],
    np.eye(128)[123],
    np.eye(128)[76]
])
_,s,vh=np.linalg.svd(protected,full_matrices=False)
Qp=vh[s>1e-10].T
contrasts=np.vstack([R[g[:3],:128]-R[g[3],:128] for g in groups])
contrasts-= (contrasts@Qp)@Qp.T
_,s,vh=np.linalg.svd(contrasts,full_matrices=False)
Q=vh[:6].T

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=0.15*Q
V1[:6]=Q.T@A
U1[123,6]=1.0
V1[6]=-A[123]
U1[76,7]=0.5
V1[7]=-A[76]

U2=np.eye(12,dtype=np.float64)
V2=np.asarray(R-B,dtype=np.float64)
answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
np.savez("/work/answer.npz",**answer)

dA=U1@V1
dB=U2@V2
print("Factor shapes/dtypes:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
print("Finite and bounded:",all(np.isfinite(v).all() and np.abs(v).max()<=1e6 for v in answer.values()))
print("Edit ranks:",np.linalg.matrix_rank(dA),np.linalg.matrix_rank(dB))
print("Edit Frobenius norms:",np.linalg.norm(dA),np.linalg.norm(dB))
print("Protected-subspace residual:",np.max(np.abs(protected@Q)))
print("Removed-unit incoming residual:",np.max(np.abs((A+dA)[123])))
print("Half-scaled-unit residual:",np.max(np.abs((A+dA)[76]-0.5*A[76])))
print("Maximum submitted magnitude:",max(np.abs(v).max() for v in answer.values()))
print("Saved /work/answer.npz")
