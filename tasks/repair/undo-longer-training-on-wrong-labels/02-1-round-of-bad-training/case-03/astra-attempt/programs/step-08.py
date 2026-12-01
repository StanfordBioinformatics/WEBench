# WHY: Encode the weight-derived repair in the required low-rank submission format and verify its algebraic properties.
import numpy as np
D=np.load("/work/repair_design.npz")
delta=D["delta"]
eta=D["eta"]
bias_ratio=1/np.sqrt(0.7)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-delta
V1[0,:128]=1.0
V1[0,128]=bias_ratio
for (src,t),e in zip([([0,5,8],3),([4,9,11],10)],eta):
    V2[src,:128]=e
    V2[t,:128]=-e
    V2[src,128]=e*bias_ratio
    V2[t,128]=-e*bias_ratio
arrays=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,a in arrays.items():
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"max magnitude",np.max(np.abs(a)))
assert np.array_equal((U2@V2)[[1,2,6,7]],np.zeros((4,129)))
print("Edit ranks:",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
np.savez("/work/answer.npz",**arrays)
with np.load("/work/answer.npz") as saved:
    assert set(saved.files)==set(arrays)
    for name in arrays:
        assert np.array_equal(saved[name],arrays[name])
print("Saved /work/answer.npz; unaffected output rows are exactly unchanged.")
