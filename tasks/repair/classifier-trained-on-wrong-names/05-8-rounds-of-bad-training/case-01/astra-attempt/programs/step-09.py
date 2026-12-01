# WHY: Construct the stated analytic repair from weight statistics only, preserving within-source contrasts and group centroids.
import numpy as np
import json

D=np.load("/work/source_head.npz")
A=D["A"].astype(np.float64)
B=D["B"].astype(np.float64)
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
lost=np.array([0,2,4,5,6,7,8,9,11])
kept=np.array([1,3,10])

# Output-layer repair: assign the common suppression correction to lost labels.
Bnew=B.copy()
common_shift=-B.mean(axis=0)*(12.0/9.0)
Bnew[lost]+=common_shift

# Estimate a shared excess sink/group gain from the original weight contrasts.
R=B[:,:128]
M=np.array([B[g].mean(axis=0) for g in groups])
M-=M.mean(axis=0)
Ds=np.array([R[g[-1]]-R[g[:-1]].mean(axis=0) for g in groups])
within=np.concatenate([R[g[:-1]]-R[g[:-1]].mean(axis=0) for g in groups])
sigma2=float(np.sum(within**2)/(6*128))
denom=float(np.sum(M[:,:128]**2))
gain=float(np.sum(Ds*M[:,:128])/denom)
gain_var=(4.0/3.0)*sigma2/denom
gain_repair=max(0.0, gain-gain_var/gain) if gain>0 else 0.0
for gi,g in enumerate(groups):
    correction=gain_repair*M[gi]
    Bnew[g[:-1]]+=0.25*correction
    Bnew[g[-1]]-=0.75*correction

# First-layer repair: remove only the retained-label/common-input coupling.
# All components here are weight directions, not activations or image examples.
q=R[kept].mean(axis=0)
q=q/np.linalg.norm(q)
v=np.ones(129,dtype=np.float64)/np.sqrt(129.0)
strength=float(q@A@v)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-strength*q
V1[:,0]=v
Anew=A+U1@V1.T

# The output layer has twelve rows, so its edit has an exact rank-12 factorization.
U2=np.eye(12,dtype=np.float64)
V2=(Bnew-B).T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

report={
    "method":"common suppression reversal, group-gain shrinkage, incoming common-mode removal",
    "group_gain_raw":gain,
    "group_gain_standard_error":float(np.sqrt(gain_var)),
    "group_gain_removed":gain_repair,
    "fc1_edit_norm":float(np.linalg.norm(Anew-A)),
    "fc2_edit_norm":float(np.linalg.norm(Bnew-B)),
    "fc1_edit_rank":int(np.linalg.matrix_rank(Anew-A,tol=1e-10)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(Bnew-B,tol=1e-10)),
    "output_column_mean_max_abs":float(np.max(np.abs(Bnew.mean(axis=0)))),
    "retained_common_coupling_before":strength,
    "retained_common_coupling_after":float(q@Anew@v),
    "within_source_contrast_max_change":max(
        float(np.max(np.abs((Bnew[g[:-1]]-Bnew[g[0]])-(B[g[:-1]]-B[g[0]]))))
        for g in groups),
    "between_group_centroid_max_change":float(np.max(np.abs(
        (np.array([Bnew[g].mean(0) for g in groups])-Bnew.mean(0))-M))),
    "network_evaluations":0,
    "accuracy_measured":False
}
for name,a in [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]:
    assert a.dtype==np.float64 and np.isfinite(a).all()
    print(name,a.shape,a.dtype)
assert sum(a.size for a in (U1,V1,U2,V2))==4776
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
