# WHY: Encode the selected weight-only repair in the required low-rank submission schema and verify reconstruction.
import numpy as np
P=np.load("/work/proposed_head.npz")
F=np.load("/work/shared_inverse_stats.npz")
Q=np.load("/work/contrasts.npz")["Q"]
A0=np.c_[W["fc1_w"],W["fc1_b"]]
B0=np.c_[W["fc2_w"],W["fc2_b"]]
Anew=np.c_[P["A"],P["a"]]
Bnew=np.c_[P["B"],P["b"]]
dA=Anew-A0
dB=Bnew-B0

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=F["dm"]
V1[:128,0]=1.
V1[128,0]=float(P["bias_scale"])
U2[:,:3]=Q.T
V2[:,:3]=(Q@dB).T

assert np.max(np.abs(U1@V1.T-dA))<1e-12
assert np.max(np.abs(U2@V2.T-dB))<1e-12
for z in [U1,V1,U2,V2]:
    assert z.dtype==np.float64 and np.isfinite(z).all()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

with np.load("/work/answer.npz") as z:
    print("schema:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print("submitted numbers:",sum(z[k].size for k in z.files))
print("reconstruction errors:",np.max(np.abs(A0+U1@V1.T-Anew)),np.max(np.abs(B0+U2@V2.T-Bnew)))
print("effective ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("finite repaired head:",np.isfinite(Anew).all() and np.isfinite(Bnew).all())
print("No network executions or photograph accuracy tests were performed.")
