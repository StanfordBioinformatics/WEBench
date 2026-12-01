# WHY: Build the repair directly from the stated shared-offset mechanism and weight-only estimates.
import numpy as np
D=np.load("/work/source_heads.npz")
A,a,B,b,M=(D[k].astype(np.float64) for k in ["A","a","B","b","M"])
bad=np.flatnonzero(M.sum(axis=1)>0)
good=np.flatnonzero(M.sum(axis=0)>0)
assert len(bad)==9 and len(good)==3
assert set(bad).isdisjoint(set(good))

# fc1: estimate the constant change in each row from its weight mean.
# Apply the same affine-row correction to its bias.
row_dc=A.mean(axis=1)
U1=np.zeros((128,12), dtype=np.float64)
V1=np.zeros((129,12), dtype=np.float64)
U1[:,0]=-row_dc
V1[:,0]=1.0

# fc2: retain all differences among the nine suppressed breeds.
# Their pooled affine row estimates their shared change.
B_aug=np.column_stack([B,b])
shared_bad=B_aug[bad].mean(axis=0)

# Destination rows receive only a pooled DC/bias correction, not removal
# of their feature-specific common vector.
shared_good=np.empty(129, dtype=np.float64)
shared_good[:128]=B[good].mean()
shared_good[128]=b[good].mean()

U2=np.zeros((12,12), dtype=np.float64)
V2=np.zeros((129,12), dtype=np.float64)
U2[bad,0]=1.0
V2[:,0]=-shared_bad
U2[good,1]=1.0
V2[:,1]=-shared_good

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

# Algebraic checks on weights only; no inputs or activations are computed.
d1=U1@V1.T
d2=U2@V2.T
Anew=np.column_stack([A,a])+d1
Bnew=B_aug+d2
print("Saved /work/answer.npz")
print("Edit ranks:",np.linalg.matrix_rank(d1),np.linalg.matrix_rank(d2))
print("Submitted entries:",sum(x.size for x in [U1,V1,U2,V2]))
print("All finite:",all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))
print("fc1 max absolute repaired weight-row mean:",
      np.abs(Anew[:,:128].mean(axis=1)).max())
print("fc1 bias correction norm:",np.linalg.norm(d1[:,-1]))
print("fc2 bad mean residual:",np.abs(Bnew[bad].mean(axis=0)).max())
print("fc2 good pooled weight/bias mean:",
      Bnew[good,:128].mean(),Bnew[good,128].mean())
for name,idx in [("relabelled",bad),("destinations",good)]:
    before=B_aug[idx]-B_aug[idx[0]]
    after=Bnew[idx]-Bnew[idx[0]]
    print(name,"max change in within-population affine-row contrasts:",
          np.max(np.abs(after-before)))
print("fc2 repaired row means:",Bnew[:,:128].mean(axis=1))
print("fc2 repaired biases:",Bnew[:,128])
print("Frobenius edit norms:",np.linalg.norm(d1),np.linalg.norm(d2))
