# WHY: Write the final rank-constrained edit from the stated weight-only repair and verify its algebraic properties.
import numpy as np
import json
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
data=np.load("/work/smooth_weight_reconstruction.npz")
Bnew=data["B"].copy()
targets=np.array([3,4,5])
missing=np.array([0,1,2,6,7,8,9,10,11])

# Correct only the common-column and bias associations of the surviving-name contrast.
r=Bnew[targets,:128].mean(0)-Bnew[missing,:128].mean(0)
den=float(r@r)
v=np.empty(129,dtype=np.float64)
v[:128]=float(r@A[:,:128].mean(1)/den)
v[128]=float(r@A[:,128]/den)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=r
V1[:,0]=-v
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((Bnew-B).T,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Anew=A+U1@V1.T
Bcheck=B+U2@V2.T
print("File written: /work/answer.npz")
print("Shapes/dtypes:",[(k,a.shape,str(a.dtype)) for k,a in dict(U1=U1,V1=V1,U2=U2,V2=V2).items()])
print("Submitted numbers:",sum(a.size for a in [U1,V1,U2,V2]))
print("All finite:",all(np.isfinite(a).all() for a in [U1,V1,U2,V2,Anew,Bcheck]))
print("Update ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("Update Frobenius norms:",np.linalg.norm(Anew-A),np.linalg.norm(Bcheck-B))
print("Output reconstruction error:",np.max(np.abs(Bcheck-Bnew)))
print("Preserved fc1 column-centered structure error:",
      np.max(np.abs((Anew[:,:128]-Anew[:,:128].mean(1,keepdims=True))-
                    (A[:,:128]-A[:,:128].mean(1,keepdims=True)))))
print("Surviving-name direction norm:",np.linalg.norm(r))
print("Shared-column correction coefficient:",v[0],"bias coefficient:",v[-1])
print("Remaining fc1 common-column/bias association:",r@Anew[:,:128].mean(1),r@Anew[:,-1])
print("fc1 norm before/after:",np.linalg.norm(A),np.linalg.norm(Anew))
print("fc2 norm before/after:",np.linalg.norm(B),np.linalg.norm(Bcheck))
print("Finite after float32 conversion:",np.isfinite(Anew.astype(np.float32)).all() and np.isfinite(Bcheck.astype(np.float32)).all())
record={
    "method":"weight-only additive suppression factor plus heteroscedastic residual shrinkage; rank-one common-column fc1 correction",
    "weight_residual_base_variance":float(data["base"]),
    "weight_corruption_variance_coefficient":float(data["extra"]),
    "fc1_edit_rank":1,"fc2_edit_rank":int(np.linalg.matrix_rank(U2@V2.T)),
    "execute_passes_used":0,
    "accuracy_measured":False
}
with open("/work/repair_design.json","w") as f: json.dump(record,f,indent=2)
