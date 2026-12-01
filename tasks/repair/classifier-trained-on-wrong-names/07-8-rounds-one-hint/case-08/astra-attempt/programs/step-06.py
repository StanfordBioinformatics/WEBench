# WHY: Construct the low-rank repair from row-offset and shared-suppression weight statistics.
import numpy as np
import json

z=np.load("/work/source_weights.npz")
A=z["fc1_w"].astype(np.float64)
B=z["fc2_w"].astype(np.float64)
b1=z["fc1_b"].astype(np.float64)
b2=z["fc2_b"].astype(np.float64)
n=A.shape[1]

# Hidden layer: empirical-Bayes shrinkage of row locations.
# Preserve negative, near-initial-variance rows rather than reviving likely inactive units.
m1=A.mean(axis=1)
v1=A.var(axis=1)
initial_variance=1.0/(3*n)
inactive=(v1 <= 1.2*initial_variance) & (m1 < 0)
active=~inactive
prior_mean=float(A.mean())
location_variance=v1/n
fault_variance=max(float(np.var(m1[active])-np.mean(location_variance[active])),
                   np.finfo(np.float64).eps)
retention=location_variance/(location_variance+fault_variance)
repaired_mean=prior_mean+retention*(m1-prior_mean)
repaired_mean[inactive]=m1[inactive]
delta1=repaired_mean-m1

# Output layer: remove row offsets, then shrink a shared suppressive direction.
m2=B.mean(axis=1)
Bc=B-m2[:,None]
common=Bc.mean(axis=0)
common-=common.mean()
beta=(Bc@common)/(common@common)
background_scale=1.4826*np.median(np.abs(common-np.median(common)))
suppression_fraction=float(np.clip(
    1-background_scale**2/np.mean(common**2), 0, 1))

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=delta1
V1[:,0]=1.0
U2[:,0]=-m2
V2[:,0]=1.0
U2[:,1]=-suppression_fraction*beta
V2[:128,1]=common

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

# Verify algebra and schema locally, without executing a network.
D1=U1@V1.T
D2=U2@V2.T
assert np.allclose(A+D1[:,:128],
                   A+delta1[:,None],rtol=0,atol=1e-15)
assert np.allclose(B+D2[:,:128],
                   Bc-suppression_fraction*np.outer(beta,common),rtol=0,atol=1e-15)
assert np.array_equal(D1[inactive],np.zeros_like(D1[inactive]))
assert all(np.isfinite(t).all() for t in (U1,V1,U2,V2))
assert sum(t.size for t in (U1,V1,U2,V2))==4776

record={
    "method":"Weight-only row-location shrinkage and shared-suppressor projection",
    "fc1_prior_mean":prior_mean,
    "fc1_fault_location_variance":fault_variance,
    "fc1_retention_range":[float(retention.min()),float(retention.max())],
    "preserved_hidden_rows":np.where(inactive)[0].tolist(),
    "fc2_shared_suppression_fraction":suppression_fraction,
    "fc2_projection_coefficients":beta.tolist(),
    "edit_ranks":[int(np.linalg.matrix_rank(D1)),int(np.linalg.matrix_rank(D2))],
    "edit_frobenius_norms":[float(np.linalg.norm(D1)),float(np.linalg.norm(D2))],
    "network_executions":0,
    "uncertainty":"No healthy head or photographs; accuracy recovery is not measured."
}
with open("/work/repair_design.json","w") as f:
    json.dump(record,f,indent=2)
print(json.dumps(record,indent=2))
with np.load("/work/answer.npz") as ans:
    print("Submission:",[(k,ans[k].shape,str(ans[k].dtype)) for k in ans.files])
