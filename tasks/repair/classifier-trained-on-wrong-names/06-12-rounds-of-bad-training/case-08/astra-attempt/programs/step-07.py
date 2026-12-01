# WHY: Assemble the chosen weight-only repair into the required rank-12 factors and audit its numerical reconstruction.
import numpy as np
Z=np.load("/work/repaired_components.npz")
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
target_A=Z["A1"]
target_B=Z["B2"]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-Z["k"]
V1[:,0]=Z["v"]
dB=target_B-B
u,s,vt=np.linalg.svd(dB,full_matrices=False)
U2[:,:3]=u[:,:3]*np.sqrt(s[:3])
V2[:,:3]=vt[:3].T*np.sqrt(s[:3])
arrays=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,a in arrays.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
assert sum(a.size for a in arrays.values())==4776
error1=np.max(np.abs(A+U1@V1.T-target_A))
error2=np.max(np.abs(B+U2@V2.T-target_B))
assert error1<1e-12 and error2<1e-12
np.savez("/work/answer.npz",**arrays)
print("Assembly audit")
print("saved /work/answer.npz")
print("factor shapes:",{n:a.shape for n,a in arrays.items()})
print("number count:",sum(a.size for a in arrays.values()))
print("effective edit ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("maximum reconstruction errors:",error1,error2)
print("fc1 affine slopes:",Z["v"][0],Z["v"][-1])
print("shared coarse-group bonus:",float(Z["gain"]))
# Confirm that the supplied backbone arrays remain byte-for-byte equal to their initial saved copies.
original=np.load("/work/weight_copy.npz")
fixed=[n for n in W if n.startswith("conv") or n=="attn_q"]
assert all(np.array_equal(W[n],original[n]) for n in fixed)
print("backbone arrays unchanged:",len(fixed))
