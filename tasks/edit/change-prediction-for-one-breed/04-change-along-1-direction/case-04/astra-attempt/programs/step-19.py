# WHY: Construct one rank-one edit from permitted feature means and weight-only geometry, without fitting or behavioral search.
import numpy as np, json
P=np.load("/work/weights.npz")
A=P["fc1_w"]; b=P["fc1_b"]; B=P["fc2_w"]
S=np.load("/work/source_measurements.npz")
G0=S["G"]; breeds=S["breeds"]
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,16)])
G=np.concatenate([G0[None,:,:],Ga.reshape(5,36,128)],axis=0)
mean_by_photo=G.mean(axis=0)
mt=mean_by_photo[:4].mean(axis=0)
mc=np.mean([mean_by_photo[breeds==k].mean(axis=0) for k in [0,1,2]],axis=0)

# Isolate a mean-contrast direction orthogonal to the weight-only linear class contrasts.
R=(B[[0,1,3]]-B[2]) @ A
_,s,Q=np.linalg.svd(R,full_matrices=False)
Q=Q[s>1e-12]
delta=mt-mc
direction=delta-Q.T@(Q@delta)
direction_norm=np.linalg.norm(direction)
q=direction/direction_norm
midpoint=q@((mt+mc)/2)

# Select a destination-favoring neuron by a weight-only relative perturbation bound.
gap=B[2]-B[[0,1,3]].max(axis=0)
spread=np.ptp(B,axis=0)
eligible=np.flatnonzero(gap>0)
cost=np.linalg.norm(np.maximum(A,0),axis=1)*spread
relative_cost=cost[eligible]/gap[eligible]
j=int(eligible[np.argmin(relative_cost)])

# Fixed amplification based solely on head operator norms and destination margins.
head_scale=np.linalg.norm(A,2)*np.linalg.norm(B[2]-B[[0,1,3]],axis=1).max()
amplification=2*head_scale/gap[j]
new_row=np.r_[amplification*q,-amplification*midpoint]
old_row=np.r_[A[j],b[j]]
U=np.zeros((128,1),dtype=np.float64); U[j,0]=1
V=(new_row-old_row)[None,:].astype(np.float64)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_moments.npz",target_mean=mt,close_mean=mc,
         direction=q,class_contrasts=R,feature_means=mean_by_photo)
description=dict(neuron=j,raw_contrast_norm=float(np.linalg.norm(delta)),
    isolated_contrast_norm=float(direction_norm),midpoint=float(midpoint),
    destination_gap=float(gap[j]),head_scale=float(head_scale),
    amplification=float(amplification),max_entry=float(np.abs(V).max()),
    class_direction_residual=float(np.linalg.norm(R@q)))
with open("/work/design.json","w") as f: json.dump(description,f,indent=2)
print(description)
print("Output weights of selected neuron:",B[:,j])
print("Saved /work/answer.npz",U.shape,V.shape,U.dtype,V.dtype)
