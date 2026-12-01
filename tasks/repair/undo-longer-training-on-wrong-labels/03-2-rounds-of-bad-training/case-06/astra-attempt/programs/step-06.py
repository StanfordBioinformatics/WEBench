# WHY: Encode the chosen weight-only repair in the required rank-12 factor schema and verify its algebra.
import numpy as np
w=np.load("/work/source_weights.npz")
p=np.load("/work/geometry_proposal.npz")
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
U1[:,0]=p["s"]
V1[0,:128]=-float(p["ka"])
V1[0,128]=-float(p["kb"])
V2[:,:128]=p["B"]-w["fc2_w"]
V2[:,128]=p["b"]-w["fc2_b"]
out=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/answer.npz",**out)
A0=np.column_stack((w["fc1_w"],w["fc1_b"]))
B0=np.column_stack((w["fc2_w"],w["fc2_b"]))
A1=np.column_stack((p["A"],p["a"]))
B1=np.column_stack((p["B"],p["b"]))
assert np.allclose(A0+U1@V1,A1,atol=1e-14,rtol=0)
assert np.allclose(B0+U2@V2,B1,atol=1e-14,rtol=0)
assert np.array_equal(V2[[4,5,9,11]],np.zeros((4,129)))
for name,x in out.items():
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.abs(x).max()<=1e6
    print(name,x.shape,x.dtype,"max magnitude",float(np.abs(x).max()))
print("Edit ranks",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("Edit Frobenius norms",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("Saved /work/answer.npz; no network evaluations performed.")
