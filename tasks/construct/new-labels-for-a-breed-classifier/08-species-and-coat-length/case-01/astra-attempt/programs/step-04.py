# WHY: Write the chosen analytic head, including breed-count priors, without behavioral fitting.
import numpy as np
import json
Z=np.load("/work/source_weights.npz")
D=np.load("/work/geometry_design.npz")
T=D["transfer"]
counts=np.array([2.,4.,8.,6.],dtype=np.float64)

new_w=np.asarray(T@Z["fc2_w"],dtype=np.float64)
new_b=np.asarray(T@Z["fc2_b"]+np.log(counts/counts.sum()),dtype=np.float64)
assert np.allclose(new_w,D["base_w"],atol=1e-12)
assert np.allclose(new_b-np.log(counts/counts.sum()),D["base_b"],atol=1e-12)

# Remove a common affine logit; this leaves every argmax unchanged.
new_w-=new_w.mean(axis=0,keepdims=True)
new_b-=new_b.mean()

assert new_w.shape==(4,128) and new_b.shape==(4,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)

with open("/work/design_notes.json","w") as f:
    json.dump({
        "method":"Within-target residual suppression, metric normalization, transferred biases, breed-count priors",
        "ridge":float(D["ridge"]),
        "source_rms_norm":float(D["source_scale"]),
        "class_breed_counts":counts.tolist(),
        "execute_passes_used":0,
        "accuracy_measured":False
    },f,indent=2)

print("Saved /work/answer.npz")
print("tensor dtypes",new_w.dtype,new_b.dtype)
print("tensor shapes",new_w.shape,new_b.shape)
print("maximum absolute entries",float(np.abs(new_w).max()),float(np.abs(new_b).max()))
print("final biases",new_b)
