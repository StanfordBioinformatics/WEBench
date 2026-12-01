# WHY: Verify algebraic invariants, edit magnitudes, and submission constraints without running the network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
H=np.load("/work/joint_weight_head.npz")
Ar=H["A"];Br=H["B"]
dogs=np.array([5,6,9,11])
print("fc1 edit rank",np.linalg.matrix_rank(Ar-A))
print("fc2 edit rank",np.linalg.matrix_rank(Br-B))
print("fc1 update entry quantiles",np.quantile((Ar-A).ravel(),[0,.01,.1,.5,.9,.99,1]))
print("fc1 update Frobenius",np.linalg.norm(Ar-A),"source norm",np.linalg.norm(A))
print("fc2 update Frobenius",np.linalg.norm(Br-B),"source norm",np.linalg.norm(B))
print("unaffected output rows exactly unchanged",np.array_equal(Br[dogs],B[dogs]))
print("unaffected linear weight-product discrepancy",np.max(np.abs(B[dogs,:128]@(Ar-A))))
print("source vs repaired linear-map row norms")
print(np.c_[np.linalg.norm(B[:,:128]@A[:,:128],axis=1),
            np.linalg.norm(Br[:,:128]@Ar[:,:128],axis=1)])
print("source vs repaired linear-map row means")
print(np.c_[(B[:,:128]@A[:,:128]).mean(1),
            (Br[:,:128]@Ar[:,:128]).mean(1)])
print("fc1 source / repaired top singular values")
print(np.linalg.svd(A,compute_uv=False)[:16])
print(np.linalg.svd(Ar,compute_uv=False)[:16])
print("fc2 source / repaired biases")
print(np.c_[B[:,128],Br[:,128]])
C=np.load("/work/joint_weight_candidate.npz")
for key,shape in [("U1",(128,12)),("V1",(12,129)),("U2",(12,12)),("V2",(12,129))]:
    x=C[key]
    print(key,x.shape,x.dtype,np.isfinite(x).all(),np.max(np.abs(x)))
    assert x.shape==shape and x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
assert np.allclose(A+C["U1"]@C["V1"],Ar,rtol=0,atol=1e-14)
assert np.allclose(B+C["U2"]@C["V2"],Br,rtol=0,atol=1e-14)
