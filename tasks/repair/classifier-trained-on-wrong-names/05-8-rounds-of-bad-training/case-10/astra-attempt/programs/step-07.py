# WHY: Finalize a weights-only repair: remove common head drift, then conservatively remove group leakage from target-versus-merged contrasts.
import numpy as np
import json
z=np.load("/work/original.npz")
A=np.c_[z["fc1_w"], z["fc1_b"]]
B=np.c_[z["fc2_w"], z["fc2_b"]]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
targets=[3,2,5]
merged=[0,1,4,6,7,8,9,10,11]

# The common target direction predicts an Adam-like, nearly uniform fc1 drift.
t=B[targets,:128].mean(0)
tc=t-t.mean()
kw=(tc@(A[:,:128].mean(1)-A[:,:128].mean()))/(tc@tc)
kb=(tc@(A[:,-1]-A[:,-1].mean()))/(tc@tc)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-tc
V1[:,0]=np.r_[np.full(128,kw),kb]
A1=A+U1@V1.T

# Shared suppression in rows whose breeds never appeared as training labels.
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[merged,0]=-1.
V2[:,0]=B[merged].mean(0)
B1=B+U2@V2.T

# Estimate extra group alignment of the target-versus-merged contrasts.
# This is entirely a covariance of weight matrices, not activation statistics.
G=np.array([B1[g].mean(0)-B1.mean(0) for g in groups])
metric=A1[:,:128]@A1[:,:128].T
numerators=[]; variances=[]; denominators=[]
for gi,(g,tg) in enumerate(zip(groups,targets)):
    gv=G[gi,:128]
    vals=(B1[g,:128]-B1[g,:128].mean(0))@metric@gv
    ti=g.index(tg)
    nv=np.delete(vals,ti)
    numerators.append((4/3)*vals[ti])
    variances.append((4/3)*np.var(nv,ddof=1))
    denominators.append(gv@metric@gv)
raw=sum(numerators)/sum(denominators)
variance=sum(variances)/sum(denominators)**2
# Conservative positive-part shrinkage toward no additional correction.
gain=max(0.,raw-variance/raw) if raw>0 else 0.
for col,(g,tg) in enumerate(zip(groups,targets),start=1):
    c=np.zeros(12)
    c[g]=-0.25
    c[tg]=0.75
    U2[:,col]=-gain*c
    V2[:,col]=G[col-1]

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
B2=B+U2@V2.T
D1=U1@V1.T; D2=U2@V2.T
stats={
    "fc1_common_weight_coefficient":float(kw),
    "fc1_common_bias_coefficient":float(kb),
    "group_leakage_raw":float(raw),
    "group_leakage_weight_uncertainty":float(np.sqrt(variance)),
    "group_leakage_shrunk":float(gain),
    "fc1_edit_rank":int(np.linalg.matrix_rank(D1)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(D2)),
    "fc1_edit_frobenius":float(np.linalg.norm(D1)),
    "fc2_edit_frobenius":float(np.linalg.norm(D2)),
    "network_evaluations":0,
}
print(json.dumps(stats,indent=2))
for g,tg in zip(groups,targets):
    ng=[j for j in g if j!=tg]
    print("group",g,
          "additional group-mean change",np.max(np.abs(B2[g].mean(0)-B1[g].mean(0))),
          "merged-pair weight preservation",
          max(np.max(np.abs((B2[i]-B2[j])-(B[i]-B[j]))) for i in ng for j in ng))
for name,array in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    print(name,array.shape,array.dtype,"finite",bool(np.isfinite(array).all()))
print("submitted numbers",sum(x.size for x in [U1,V1,U2,V2]))
with open("/work/repair_summary.json","w") as f:
    json.dump(stats,f,indent=2)
