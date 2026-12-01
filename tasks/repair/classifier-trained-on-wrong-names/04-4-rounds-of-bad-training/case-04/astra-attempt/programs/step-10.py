# WHY: Encode the chosen weight-only coupled repair in the required low-rank submission format.
import numpy as np
w=np.load("/work/supplied.npz")
r=np.load("/work/coupled_geometry.npz")
dy=r["dy"]
e=r["e"]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=dy
V1[:,0]=1.0
U2[:,0]=e
D2=np.column_stack([r["B"]-w["fc2_w"],r["c"]-w["fc2_b"]])
V2[:,0]=e@D2

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

A_reconstructed=np.column_stack([w["fc1_w"],w["fc1_b"]])+U1@V1.T
B_reconstructed=np.column_stack([w["fc2_w"],w["fc2_b"]])+U2@V2.T
print("fc1 reconstruction error",
      np.max(np.abs(A_reconstructed-np.column_stack([r["A"],r["b"]]))))
print("fc2 reconstruction error",
      np.max(np.abs(B_reconstructed-np.column_stack([r["B"],r["c"]]))))
with np.load("/work/answer.npz") as f:
    print("schema",[(k,f[k].shape,str(f[k].dtype)) for k in f.files])
    print("numbers",sum(f[k].size for k in f.files))
    print("finite",all(np.isfinite(f[k]).all() for k in f.files))
print("No network executions or photograph accuracy tests were performed.")
