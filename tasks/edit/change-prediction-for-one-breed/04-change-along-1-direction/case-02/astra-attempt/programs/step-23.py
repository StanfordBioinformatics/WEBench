# WHY: Apply the explicit geometric direction-removal mechanism to every retained-breed mean, without fitting outputs or scoring parameter choices.
import numpy as np, shutil
shutil.copyfile("/work/answer.npz","/work/unprotected.npz")
M=np.load("/work/all_source_measurements.npz")
D=np.load("/work/design_summaries.npz")
G=M["features"]; ids=M["image_ids"]
breeds=np.concatenate([np.full(4,14),W["close_breeds"],W["unrelated_breeds"]]).astype(int)
sample_breeds=breeds[ids]
mu_b=D["background_mean"]; mu_t=D["target_mean"]
protected=np.column_stack([
    G[sample_breeds==breed].mean(axis=0)-mu_b
    for breed in range(16) if breed!=14
])
L,s,_=np.linalg.svd(protected,full_matrices=False)
B=L[:,s>s[0]*1e-10]
q0=D["direction"]
q=q0-B@(B.T@q0)
normalizer=float(q@(mu_t-mu_b))
assert normalizer>0
q=q/normalizer
threshold=float(q@((mu_t+mu_b)/2))
j=int(D["neuron"]); gain=float(D["gain"])
A=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc1_b"],dtype=np.float64)
U=np.zeros((128,1),dtype=np.float64); U[j,0]=1.0
V=np.concatenate([gain*q-A[j],[-gain*threshold-b[j]]])[None,:]
assert np.isfinite(V).all() and np.abs(V).max()<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/protected_design.npz",
         basis=B,direction=q,threshold=np.array(threshold),
         neuron=np.array(j),gain=np.array(gain))
print("Removed mean-subspace dimension:",B.shape[1])
print("Remaining concept normalization:",normalizer)
print("Protected-direction orthogonality error:",np.max(np.abs(protected.T@q)))
print("Direction norm:",np.linalg.norm(q),"threshold:",threshold)
print("Maximum submitted entry magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("Final protected version written to /work/answer.npz")
