# WHY: Write the selected weight-only design as a symmetric two-logit head, leaving all fixed layers untouched.
import numpy as np
z=np.load("/work/weight_geometry.npz")
d=np.load("/work/convex_weight_design.npz")
A=z["A"]; b=z["b"]
alpha=d["alpha"].astype(np.float64)
v=alpha@A
beta=float(alpha@b)
new_fc2_w=np.stack([0.5*v,-0.5*v]).astype(np.float64)
new_fc2_b=np.array([0.5*beta,-0.5*beta],dtype=np.float64)
assert new_fc2_w.shape==(2,128)
assert new_fc2_b.shape==(2,)
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max())<=1e6
assert abs(alpha.sum())<1e-10
assert abs(alpha[z["long"]].sum()-1)<1e-10
assert abs(alpha[z["short"]].sum()+1)<1e-10
np.savez("/work/answer.npz",new_fc2_w=new_fc2_w,new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Regularization:",float(d["lam"]))
print("Head row norms:",np.linalg.norm(new_fc2_w,axis=1))
print("Head biases:",new_fc2_b)
print("Maximum absolute entry:",max(np.abs(new_fc2_w).max(),np.abs(new_fc2_b).max()))
print("Archive keys:",np.load("/work/answer.npz").files)
