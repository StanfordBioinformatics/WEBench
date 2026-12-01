# WHY: Assemble the final weight-only repair and verify its factorization, ranks, finite values, and protected linear products.
import numpy as np
import json
H=np.load("/work/joint_weight_head.npz")
G=np.load("/work/contrast_geometry.npz")
A0=np.c_[W["fc1_w"],W["fc1_b"]]
B0=np.c_[W["fc2_w"],W["fc2_b"]]
U1=H["U1"].copy()
V1=H["V1"].copy()
Uc=G["Uc"]; P=G["inputP"]
cat_gain=float(np.exp(np.mean(np.log(G["cat_ratio"]))))
dog_gain=float(np.exp(np.mean(np.log(G["dog_ratio"]))))
boost=float(np.clip(dog_gain/cat_gain-1.,0.,.25))
r=Uc.shape[1]
U1[:,2:2+r]=Uc
V1[2:2+r,:128]=boost*(Uc.T@H["A"][:,:128]@P)
V1[2:2+r,128]=0.
U2=np.eye(12,dtype=np.float64)
V2=H["B"]-B0
arrays={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for k in arrays:
    arrays[k]=np.asarray(arrays[k],dtype=np.float64)
    assert np.isfinite(arrays[k]).all()
    assert np.max(np.abs(arrays[k]))<=1e6
Ar=A0+U1@V1
Br=B0+U2@V2
dogs=[5,6,9,11];active=[2,4,5,6,9,11]
extra=Ar-H["A"]
print("trunk-relative geometric gains: cats, dogs",cat_gain,dog_gain)
print("contrast boost",boost)
print("edit ranks",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("edit Frobenius norms",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("extra correction rowmean max",np.max(np.abs(extra[:,:128].mean(1))))
print("extra correction protected linear-product max",np.max(np.abs(Br[active,:128]@extra)))
print("total unaffected linear-product max",np.max(np.abs(B0[dogs,:128]@(Ar-A0))))
print("unaffected fc2 rows unchanged",np.array_equal(Br[dogs],B0[dogs]))
np.savez("/work/answer.npz",**arrays)
with open("/work/repair_design.json","w") as f:
    json.dump({
        "method":"weight-distribution restoration, shared nonnegative suppression removal, rank-two incoming mean/bias correction, protected contrast gain",
        "contrast_boost":boost,
        "fc1_edit_rank":int(np.linalg.matrix_rank(U1@V1)),
        "fc2_edit_rank":int(np.linalg.matrix_rank(U2@V2)),
        "network_executions":0,
        "accuracy_not_measured":True
    },f,indent=2)
print("written /work/answer.npz")
