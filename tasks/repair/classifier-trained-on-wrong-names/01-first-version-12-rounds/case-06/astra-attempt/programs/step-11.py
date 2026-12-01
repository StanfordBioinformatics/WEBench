# WHY: Construct the rank-limited repair from the stated weight-space design and save the required submission.
import numpy as np
import json
np.set_printoptions(precision=5,suppress=True,linewidth=180)

A0=np.column_stack([W["fc1_w"],W["fc1_b"]])
B0=np.column_stack([W["fc2_w"],W["fc2_b"]])
z=np.load("/work/conservative_design.npz")
A=z["A"].copy()
C=np.load("/work/proposed_head.npz")["B"].copy()
T=np.array([3,6,10])
groups=[np.array([0,1,3,11]),np.array([5,6,7,9]),np.array([2,4,8,10])]
group_id=np.empty(12,dtype=int)
for k,g in enumerate(groups):
    group_id[g]=k

# Remove within-group leakage along the two coarse-group weight directions.
H=np.stack([C[g].mean(0) for g in groups])
F=H[:,:128]@A[:,:128]
D=C-H[group_id]
coarse_coeff=(D[:,:128]@A[:,:128])@np.linalg.pinv(F,rcond=1e-10)
fine=D-coarse_coeff@H

# Half-strength norm equalization: geometric midpoint of original and equal gains.
fine_norm=np.linalg.norm(fine[:,:128]@A[:,:128],axis=1)
scales=np.ones(12)
for g in groups:
    reference=np.median(fine_norm[g])
    scales[g]=np.sqrt(reference/np.maximum(fine_norm[g],1e-12))
fine*=scales[:,None]
for g in groups:
    fine[g]-=fine[g].mean(0)

# Preserve the learned coarse-group orientation, with an intermediate weight-space gain.
Q=B0[T]-B0[T].mean(0)
coarse_gain=np.sqrt(np.linalg.norm(F)/np.linalg.norm(Q[:,:128]@A[:,:128]))
B=coarse_gain*Q[group_id]+fine

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:2]=z["X"][:,1:]
V1[:,:2]=-z["V"].T
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((B-B0).T,dtype=np.float64)
assert np.max(np.abs(A0+U1@V1.T-A))<1e-12
assert np.max(np.abs(B0+U2@V2.T-B))<1e-12
for t in [U1,V1,U2,V2]:
    assert t.dtype==np.float64 and np.all(np.isfinite(t))
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/final_head_analysis.npz",A=A,B=B,H=H,Q=Q,fine=fine,
         coarse_coeff=coarse_coeff,scales=scales,coarse_gain=coarse_gain)

report={
    "fc1_edit_rank":int(np.linalg.matrix_rank(U1@V1.T,tol=1e-10)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(U2@V2.T,tol=1e-10)),
    "fc1_edit_norm":float(np.linalg.norm(A-A0)),
    "fc2_edit_norm":float(np.linalg.norm(B-B0)),
    "coarse_gain":float(coarse_gain),
    "fine_scales":scales.tolist(),
    "submitted_numbers":sum(t.size for t in [U1,V1,U2,V2]),
    "execute_passes_used":0
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Repaired fc2 row norms:",np.linalg.norm(B[:,:128],axis=1))
print("Coarse orthogonality residual:",np.linalg.norm((fine[:,:128]@A[:,:128])@F.T))
print("Saved /work/answer.npz")
