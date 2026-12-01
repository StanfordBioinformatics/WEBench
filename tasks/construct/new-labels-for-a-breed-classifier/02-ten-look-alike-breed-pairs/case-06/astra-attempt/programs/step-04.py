# WHY: NORM-PRESERVING MERGE — construct the target head analytically from source-head weights.
import numpy as np
z=np.load("/work/source_head.npz")
A=z["fc2_w"].astype(np.float64)
b=z["fc2_b"].astype(np.float64)
pairs=z["pairs"]

# Remove the common source logit before class-dependent rescaling.
C=A-A.mean(axis=0,keepdims=True)
d=b-b.mean()
M=C[pairs].mean(axis=1)
q=d[pairs].mean(axis=1)

# Preserve RMS discriminative row magnitude when merging each pair.
rms=np.sqrt(np.mean(np.sum(C[pairs]**2,axis=2),axis=1))
gain=rms/np.linalg.norm(M,axis=1)
new_fc2_w=np.asarray(gain[:,None]*M,dtype=np.float64)
new_fc2_b=np.asarray(gain*q,dtype=np.float64)

assert new_fc2_w.shape==(10,128) and new_fc2_b.shape==(10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Pair gains:",gain)
print("Output row norms:",np.linalg.norm(new_fc2_w,axis=1))
print("No network execution or photograph-based testing was performed.")
