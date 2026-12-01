# WHY: Write the selected weight-statistical repair as rank-12 factors, without running or fitting to network behavior.
import numpy as np
D=np.load("/work/weights.npz")
E=np.load("/work/repair_estimates.npz")
A=np.column_stack([D["fc1_w"],D["fc1_b"]])
B=np.column_stack([D["fc2_w"],D["fc2_b"]])
drift=E["restored_norms"]
offset=E["offset"]

# AdamW's known multiplicative decay over the 49 faulty steps.
decay=float(np.float32(1.0-1e-3*5e-4))**49
target_A=(A-drift[:,None])/decay
target_B=(B+offset[:,None])/decay
delta_A=target_A-A
delta_B=target_B-B

# Keep the dominant incoming drift plus the best available low-rank decay reversal.
u,s,v=np.linalg.svd(delta_A,full_matrices=False)
root=np.sqrt(s[:12])
U1=np.asarray(u[:,:12]*root[None,:],dtype=np.float64)
V1=np.asarray(root[:,None]*v[:12],dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(delta_B,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("output-row corrections",offset)
print("incoming drift: mean, std, min, max",
      drift.mean(),drift.std(),drift.min(),drift.max())
print("decay factor",decay)
print("incoming edit singular values",s[:14])
print("incoming rank-12 truncation Frobenius error",
      np.linalg.norm(delta_A-U1@V1))
print("first-layer rowmean before/after",
      A[:,:128].mean(),(A+U1@V1)[:,:128].mean())
for name,val in [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]:
    print(name,val.shape,val.dtype,"finite",np.isfinite(val).all(),"maxabs",np.abs(val).max())
