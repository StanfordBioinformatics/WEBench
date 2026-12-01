# WHY: Write the stated weight-only repair as rank-1 and rank-2 edits, then verify its algebra and submission schema.
import numpy as np, json
W=np.load("/work/weights_copy.npz")
A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=W["mislabel_matrix"]

m1=A.mean(axis=1)
m2=B.mean(axis=1)
d1=m1-m1.mean()
d2=m2-m2.mean()

# The mask identifies true labels erased during fine-tuning.
erased=(M.sum(axis=1)>0).astype(np.float64)
erased_fraction=erased.mean()
# Feature-varying part of the shared output column mean.
shared=(B-m2[:,None]).mean(axis=0)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

# Remove row-dependent DC shifts, including the corresponding bias shift.
U1[:,0]=-d1
V1[:,0]=1.0
U2[:,0]=-d2
V2[:,0]=1.0

# Shrink the inferred shared erased-label suppression by 75%, not fully.
alpha=0.75
U2[:,1]=-alpha/erased_fraction*erased
V2[:128,1]=shared

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
np.savez("/work/answer.npz",**answer)

D1=U1@V1.T
D2=U2@V2.T
Anew=np.column_stack([A,a])+D1
Bnew=np.column_stack([B,b])+D2
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in answer.values())
assert sum(x.size for x in answer.values())==4776
assert np.linalg.matrix_rank(D1)<=12
assert np.linalg.matrix_rank(D2)<=12
assert np.allclose(Anew[:,:128].mean(1),m1.mean(),atol=1e-14)
assert np.allclose(Bnew[:,:128].mean(1),m2.mean(),atol=1e-14)

print("Saved /work/answer.npz")
print("Shapes:",{k:v.shape for k,v in answer.items()})
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Preserved fc1 overall weight mean:",m1.mean())
print("Erased-label indices:",np.flatnonzero(erased))
print("Shared suppression correction fraction:",alpha)
print("Finite:",all(np.isfinite(x).all() for x in answer.values()))
print("Network executions: none; photograph accuracy not measured.")
with open("/work/repair_design.json","w") as f:
    json.dump({
        "fc1":"Equalize weight-row means to their original grand mean; apply identical row corrections to biases.",
        "fc2":"Equalize weight-row means and corresponding biases; subtract 0.75/erased_fraction times the centered shared column mean from erased rows.",
        "alpha":alpha,
        "executions":0,
        "uncertainty":"Healthy row means and photographic accuracy are unavailable."
    },f,indent=2)
