# WHY: Write the analytic weight-only repair, padded to the required rank-12 factor shapes.
import numpy as np
import json
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"],dtype=np.float64)

bad=(M.sum(axis=1)>0)
good=~bad
m=A.mean(axis=1)
d=B[bad].mean(axis=0)
dc=float(d.mean())

# fc1: remove its estimated row-constant drift, including the corresponding
# constant bias drift. No centered, feature-specific weight is changed.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-m
V1[:,0]=1.0

# fc2: remove a single shared donor-row change. Preserve all donor-to-donor
# weight/bias differences and leave recipient rows exactly unchanged.
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=bad.astype(np.float64)
V2[:128,0]=-d
V2[128,0]=-dc

out=Path("/work")
out.mkdir(exist_ok=True)
np.savez(out/"answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

# Algebraic verification of the edits only; no network is run.
D1=U1@V1.T
D2=U2@V2.T
Anew=A+D1[:,:128]
Bnew=B+D2[:,:128]
anew=a+D1[:,128]
bnew=b+D2[:,128]
assert all(np.isfinite(x).all() for x in (U1,V1,U2,V2))
assert np.array_equal(Bnew[good],B[good])
assert np.array_equal(bnew[good],b[good])
assert np.max(np.abs(Anew.mean(axis=1)))<1e-14
assert np.max(np.abs(Bnew[bad].mean(axis=0)))<1e-14
print("file",out/"answer.npz")
print("factor shapes",[(k,v.shape,str(v.dtype)) for k,v in
      dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("edit ranks",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("edit norms",np.linalg.norm(D1),np.linalg.norm(D2))
print("max absolute repaired fc1 row mean",np.max(np.abs(Anew.mean(1))))
print("max absolute repaired donor mean column",np.max(np.abs(Bnew[bad].mean(0))))
print("fc2 donor/recipient bias means",bnew[bad].mean(),bnew[good].mean())
print("recipient weights and biases unchanged:",
      np.array_equal(Bnew[good],B[good]) and np.array_equal(bnew[good],b[good]))
print("submitted numbers",sum(x.size for x in [U1,V1,U2,V2]))
with open(out/"repair_design.json","w") as f:
    json.dump({
      "fc1":"subtract each weight-row mean from that row and its bias",
      "fc2":"subtract mean donor weight vector from each donor; subtract its scalar mean from donor biases",
      "donor_rows":np.flatnonzero(bad).tolist(),
      "recipient_rows_unchanged":np.flatnonzero(good).tolist(),
      "actual_ranks":[1,1],
      "network_evaluations":0,
      "uncertainty":"Healthy head and photographs unavailable; accuracy is unverified."
    },f,indent=2)
