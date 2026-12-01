# WHY: Write the fixed, weight-derived repair and verify its factors without running a network.
import numpy as np
w=np.load("/work/weights.npz")
design=np.load("/work/repair_design.npz")
old=np.column_stack((w["fc2_w"],w["fc2_b"]))
new=design["Jnew"]
answer={
 "U1":np.zeros((128,12),dtype=np.float64),
 "V1":np.zeros((129,12),dtype=np.float64),
 "U2":np.eye(12,dtype=np.float64),
 "V2":np.asarray((new-old).T,dtype=np.float64)
}
np.savez("/work/answer.npz",**answer)
r=np.load("/work/answer.npz")
assert set(r.files)=={"U1","V1","U2","V2"}
for k,v in answer.items():
 assert r[k].shape==v.shape and r[k].dtype==np.float64
 assert np.isfinite(r[k]).all()
reconstructed=old+r["U2"]@r["V2"].T
print("Saved /work/answer.npz")
print("Submitted numbers:",sum(x.size for x in answer.values()))
print("fc1 edit rank:",np.linalg.matrix_rank(r["U1"]@r["V1"].T))
print("fc2 edit rank:",np.linalg.matrix_rank(r["U2"]@r["V2"].T))
print("Maximum reconstruction error:",np.max(np.abs(reconstructed-new)))
print("fc2 edit singular values:",np.linalg.svd(new-old,compute_uv=False))
# These constant inputs are solely for an optional, fixed-candidate finite-output sanity check.
np.save("/work/sanity_inputs.npy",np.stack([
 np.zeros(12288,dtype=np.float64),
 np.full(12288,-2.,dtype=np.float64),
 np.full(12288,2.,dtype=np.float64)
]))
