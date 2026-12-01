# WHY: Build a conservative low-rank repair from the measured weight-only shared components, then verify its algebra and file schema.
import numpy as np
import json

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"])
lost=np.flatnonzero(M.sum(axis=1)>0)
kept=np.flatnonzero(M.sum(axis=1)==0)

# Rank-one fc1 repair: shrink the dominant row-constant component,
# including the bias component correlated with that weight direction.
r=A.mean(axis=1)
rc=r-r.mean()
bias_slope=float(rc @ (a-a.mean()) / (rc @ rc))
fc1_removal=0.9
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-fc1_removal*r
V1[:128,0]=1.0
V1[128,0]=bias_slope

# Rank-two fc2 repair: remove the common suppression of lost labels.
# Preserve class-specific row means and all pairwise within-set contrasts.
L=B[lost].mean(axis=0)
shared_shape_removal=0.9
lost_correction=np.r_[
    L.mean()+shared_shape_removal*(L-L.mean()),
    b[lost].mean()
]
kept_correction=np.r_[
    np.full(128,B[kept].mean(),dtype=np.float64),
    b[kept].mean()
]
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[lost,0]=1.0
U2[kept,1]=1.0
V2[:,0]=-lost_correction
V2[:,1]=-kept_correction

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
path="/work/answer.npz"
np.savez(path,**answer)

D1=U1@V1.T
D2=U2@V2.T
Anew=np.column_stack([A,a])+D1
Bnew=np.column_stack([B,b])+D2
ranks=[int(np.linalg.matrix_rank(D1)),int(np.linalg.matrix_rank(D2))]
assert ranks[0]<=12 and ranks[1]<=12
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in answer.values())
assert sum(x.size for x in answer.values())==4776
for idx in (lost,kept):
    old=np.column_stack([B,b])[idx]
    new=Bnew[idx]
    assert np.allclose(new-new[0],old-old[0],atol=1e-14,rtol=0)

with np.load(path) as f:
    assert set(f.files)==set(answer)
    for key,value in answer.items():
        assert np.array_equal(f[key],value)

notes={
    "method":"Weight-only shared-component repair; no network execution or photographs.",
    "fc1_row_mean_removal":fc1_removal,
    "fc1_bias_slope":bias_slope,
    "fc2_centered_shared_removal":shared_shape_removal,
    "lost_labels":lost.tolist(),
    "retained_labels":kept.tolist(),
    "edit_ranks":ranks,
    "accuracy_evaluated":False
}
with open("/work/repair_notes.json","w") as f:
    json.dump(notes,f,indent=2)

print("Saved:",path)
print("Edit ranks:",ranks)
print("Submitted numbers:",sum(x.size for x in answer.values()))
print("fc1 bias slope:",bias_slope)
print("Edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("fc1 row-mean standard deviation before/after:",
      r.std(),Anew[:,:128].mean(axis=1).std())
print("fc2 repaired row means:",Bnew[:,:128].mean(axis=1))
print("Within-set output-row contrasts verified unchanged.")
print("No network executions or accuracy measurements performed.")
