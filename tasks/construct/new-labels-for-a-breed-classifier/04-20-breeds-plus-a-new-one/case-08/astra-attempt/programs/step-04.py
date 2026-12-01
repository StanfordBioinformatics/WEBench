# WHY: Write the stated analytic, weight-only zero-shot head. The fixed blend
# shares toy-dog attributes, matches existing row norms, and adds a group-prior
# offset. No network behavior is used to select any coefficient.
import numpy as np
import json

z=np.load("/work/source_weights.npz")
V=np.asarray(z["fc2_w"],dtype=np.float64)
b=np.asarray(z["fc2_b"],dtype=np.float64)
mu=V.mean(axis=0)
bm=float(b.mean())
C=V-mu
cb=b-bm
toy=np.array([15,17,18])

shared=0.5*(C[toy].mean(axis=0)+np.median(C[toy],axis=0))
direction=0.85*shared+0.15*C[15]
shared_bias=0.5*(cb[toy].mean()+np.median(cb[toy]))
direction_bias=0.85*shared_bias+0.15*cb[15]
target_norm=float(np.linalg.norm(C[toy],axis=1).mean())
scale=target_norm/float(np.linalg.norm(direction))
prior_offset=float(np.log(20.0))

new_w=np.vstack((V,mu+scale*direction)).astype(np.float64)
new_b=np.concatenate((b,[bm+scale*direction_bias+prior_offset])).astype(np.float64)
assert new_w.shape==(21,128) and new_b.shape==(21,)
assert np.array_equal(new_w[:20],V)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

metadata={
    "method":"centered toy-dog mean/median blend, norm matching, group-prior offset",
    "toy_indices":toy.tolist(),
    "shared_fraction":0.85,
    "additional_minpin_fraction":0.15,
    "scale":scale,
    "centered_new_row_norm":target_norm,
    "prior_offset":prior_offset,
    "new_bias":float(new_b[20]),
    "network_execution_passes_used":0,
    "photographic_accuracy_tested":False
}
with open("/work/design.json","w") as f:
    json.dump(metadata,f,indent=2)
print(json.dumps(metadata,indent=2))
print("Original 20 rows and biases preserved exactly.")
print("Submission:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Largest absolute entry:",float(max(np.abs(new_w).max(),np.abs(new_b).max())))
