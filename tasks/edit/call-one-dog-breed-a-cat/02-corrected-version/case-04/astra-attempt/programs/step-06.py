# WHY: Construct a fixed, weight-only rank-4 edit and derive its algebraic and finite-range properties.
import numpy as np
import json
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
d = np.asarray(W["fc2_w"][1] - W["fc2_w"][0], dtype=np.float64)
R = np.column_stack((A,b))

# Small-output cat rows minimize the cost of an all-domain compensation envelope.
donors = np.array([70,80,74,123])
assert np.all(d[donors] < 0)
envelope = ((-d[donors,None])*np.maximum(R[donors],0)).sum(axis=0)

# Fixed specialist hypothesis, selected from weight geometry before any execution.
centre = (d[90]*R[90]+d[92]*R[92])/(d[90]+d[92])
detectors = np.stack([centre, 0.5*(centre+R[23]), 0.5*(centre+R[119])])
thresholds = 0.5*np.linalg.norm(detectors[:,:128],axis=1)
detectors[:,-1] -= thresholds
gains = 4.0*np.array([d[90]+d[92],d[23],d[119]])

new_rows = np.empty((4,129),dtype=np.float64)
new_rows[0] = envelope/(-d[donors[0]])
for k in range(3):
    new_rows[k+1] = gains[k]*detectors[k]/(-d[donors[k+1]])

U = np.zeros((128,4),dtype=np.float64)
V = np.empty((129,4),dtype=np.float64)
for k,i in enumerate(donors):
    U[i,k] = 1.0
    V[:,k] = new_rows[k]-R[i]
np.savez("/work/answer.npz", U=U, V=V)

# For z=[g;1]>=0:
# sum_j (-d_j)*relu(R_j z) <= envelope z.
# The replacement contributes envelope z plus nonnegative detector penalties.
# Thus the edited dog-minus-cat margin cannot increase in exact arithmetic.
print("donor rows", donors.tolist())
print("detector thresholds", thresholds.tolist())
print("detector gains", gains.tolist())
print("envelope norm", float(np.linalg.norm(envelope)))
print("update rank", int(np.linalg.matrix_rank(V)))
print("update singular values", np.linalg.svd(V,compute_uv=False))
print("max absolute submitted number", float(max(abs(U).max(),abs(V).max())))

# Conservative absolute-value bounds over all allowed inputs; these are bounds, not activations.
bound = 100.0
bounds = {}
for layer in [1,2,3]:
    K = np.asarray(W[f"conv{layer}_w"])
    c = np.asarray(W[f"conv{layer}_b"])
    bound = float(np.max(np.sum(abs(K),axis=(1,2,3))*bound+abs(c)))
    bounds[f"conv{layer}"] = bound
K = np.asarray(W["conv4_w"])
bound = float(bound + np.max(np.sum(abs(K),axis=(1,2,3))*bound+abs(W["conv4_b"])))
bounds["residual4"] = bound
for layer in [5,6]:
    K = np.asarray(W[f"conv{layer}_w"])
    bound = float(np.max(np.sum(abs(K),axis=(1,2,3))*bound+abs(W[f"conv{layer}_b"])))
    bounds[f"conv{layer}"] = bound
bounds["attention_score"] = float(np.sum(abs(W["attn_q"]))*bound)
Rp = R + U@V.T
head_bound = np.sum(abs(Rp[:,:128]),axis=1)*bound+abs(Rp[:,-1])
logit_bounds = abs(W["fc2_w"])@head_bound+abs(W["fc2_b"])
print("conservative trunk bounds",bounds)
print("conservative logit magnitude bounds",logit_bounds)
assert np.all(np.isfinite(U)) and np.all(np.isfinite(V))
assert float(np.max(logit_bounds)) < np.finfo(np.float32).max/100
with open("/work/design.json","w") as f:
    json.dump({"donors":donors.tolist(),"specialist_centre":[90,92],
               "side_rows":[23,119],"thresholds":thresholds.tolist(),
               "gains":gains.tolist(),
               "frozen_before_execute":True,
               "breed_identity_unverified":True},f,indent=2)
