# WHY: Encode the chosen weight-only repair in the required rank-12 submission schema and verify its numerical reconstruction.
import numpy as np
import hashlib
z=np.load("/work/weights.npz")
d=np.load("/work/final_design.npz")
A=np.column_stack((z["fc1_w"],z["fc1_b"]))
B=np.column_stack((z["fc2_w"],z["fc2_b"]))
delta=d["delta"]
C=d["C"]
u,s,vt=np.linalg.svd(delta,full_matrices=False)
rank=int(np.sum(s>s[0]*1e-10))
assert rank<=12
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:rank]=u[:,:rank]*np.sqrt(s[:rank])
V1[:,:rank]=vt[:rank].T*np.sqrt(s[:rank])
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((C-B).T,dtype=np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert sum(v.size for v in answer.values())==4776
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in answer.values())
np.savez("/work/answer.npz",**answer)
print("fc1 edit rank",rank)
print("fc1 reconstruction max error",np.max(np.abs(U1@V1.T-delta)))
print("fc2 reconstruction max error",np.max(np.abs(B+U2@V2.T-C)))
print("edit norms",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("repaired fc2 leading singular values",np.linalg.svd(C,compute_uv=False)[:5])
print("all submitted tensors finite",all(np.isfinite(v).all() for v in answer.values()))
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
