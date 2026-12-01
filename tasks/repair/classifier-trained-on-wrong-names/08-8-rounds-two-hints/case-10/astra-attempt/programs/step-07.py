# WHY: Construct and audit a low-rank, weight-only repair of the stated shared-row and row-constant fault.
import numpy as np
import json

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"],dtype=np.float64)
N=np.flatnonzero(M.sum(axis=1))
R=np.flatnonzero(M.sum(axis=0))

# Preserve weak units whose incoming and outgoing weights remain initialization-scale.
m=A.mean(axis=1)
weak=(np.max(np.abs(B),axis=0)<=1/np.sqrt(128)) & (
    np.linalg.norm(A-m[:,None],axis=1)<=0.6)
offset=m.copy()
offset[weak]=0.0

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-offset
V1[:,0]=1.0

# Remove the common affected-row component, retaining their pairwise differences.
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[N,0]=-1.0
V2[:128,0]=B[N].mean(axis=0)
V2[128,0]=b[N].mean()

# Estimate the smaller recipient row constants from their weight means.
recipient_means=B[R].mean(axis=1)
U2[R,1]=-recipient_means
V2[:,1]=1.0

# Equalize subset-average biases without disturbing within-subset bias contrasts.
U2[R,2]=-1.0
V2[128,2]=(b[R]-recipient_means).mean()

d1=U1@V1.T
d2=U2@V2.T
H1=np.column_stack([A,a])+d1
H2=np.column_stack([B,b])+d2
payload=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert all(z.dtype==np.float64 and np.isfinite(z).all() for z in payload.values())
assert np.linalg.matrix_rank(d1)<=12 and np.linalg.matrix_rank(d2)<=12
assert np.max(np.abs(H1[weak]-np.column_stack([A,a])[weak]))==0
contrast_error=np.max(np.abs(
    (H2[N]-H2[N[0]])-
    (np.column_stack([B,b])[N]-np.column_stack([B,b])[N[0]])
))
assert contrast_error<1e-12
np.savez("/work/answer.npz",**payload)

audit={
    "design":"fc1 row-offset removal with weak-unit guard; fc2 shared affected-row removal and recipient constant correction",
    "affected":N.tolist(),
    "recipients":R.tolist(),
    "unchanged_fc1_rows":np.flatnonzero(weak).tolist(),
    "edit_ranks":[int(np.linalg.matrix_rank(d1)),int(np.linalg.matrix_rank(d2))],
    "affected_pairwise_augmented_contrast_error":float(contrast_error),
    "network_executions":0,
}
with open("/work/repair_audit.json","w") as f:
    json.dump(audit,f,indent=2)
print("CONSTRUCTION AUDIT")
print(json.dumps(audit,indent=2))
print("fc1 corrected row-mean maximum:",np.max(np.abs(H1[~weak,:128].mean(axis=1))))
print("fc2 affected shared-weight maximum:",np.max(np.abs(H2[N,:128].mean(axis=0))))
print("fc2 recipient row means:",H2[R,:128].mean(axis=1))
print("fc2 subset bias means:",H2[N,-1].mean(),H2[R,-1].mean())
print("submitted numbers:",sum(z.size for z in payload.values()))
print("wrote /work/answer.npz")
