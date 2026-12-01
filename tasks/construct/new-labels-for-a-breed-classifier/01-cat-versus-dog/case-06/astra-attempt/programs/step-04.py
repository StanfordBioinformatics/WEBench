# WHY: Write the fixed weight-only design as two affine, entropy-corrected breed-group aggregates.
import numpy as np
Z = np.load("/work/head_weights.npz")
D = np.load("/work/weight_design.npz")
A,b = Z["A"],Z["b"]
a = D["a"]
pc = a[:8]/a[:8].sum()
pd = -a[8:]/(-a[8:]).sum()
assert np.all(pc>0) and np.all(pd>0)
Hc = -np.dot(pc,np.log(pc))
Hd = -np.dot(pd,np.log(pd))
new_w = np.vstack((pc@A[:8], pd@A[8:])).astype(np.float64)
new_b = np.array([pc@b[:8]+Hc, pd@b[8:]+Hd],dtype=np.float64)
assert new_w.shape == (2,128) and new_b.shape == (2,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b))) <= 1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Group entropies:", Hc,Hd)
print("Output biases:", new_b)
print("Cat-minus-dog bias:", new_b[0]-new_b[1])
print("Cat-minus-dog weight norm:", np.linalg.norm(new_w[0]-new_w[1]))
print("Tensor dtypes:", new_w.dtype,new_b.dtype)
