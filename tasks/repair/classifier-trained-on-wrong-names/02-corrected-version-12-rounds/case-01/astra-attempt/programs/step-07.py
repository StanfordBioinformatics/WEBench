# WHY: Write a repair derived entirely from head-weight statistics, with no network evaluations or behavioral fitting.
import numpy as np
import json

A=np.c_[np.asarray(W["fc1_w"]),np.asarray(W["fc1_b"])]
B=np.c_[np.asarray(W["fc2_w"]),np.asarray(W["fc2_b"])]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[3,7,8]
donors=[j for j in range(12) if j not in targets]

# fc1: identify excess common incoming weights only where the three
# recipient readouts have substantially less variation than donor readouts.
tv=B[targets,:128].var(axis=0,ddof=1)
dv=B[donors,:128].var(axis=0,ddof=1)
collapse=np.maximum(0.,1.-tv/(dv+1e-12))
reference=np.flatnonzero(collapse<.25)
rowmean=A[:,:128].mean(axis=1)
cap=np.quantile(128*rowmean[reference],.95)
shift=np.maximum(rowmean-cap/128,0.)*collapse

# Estimate a common incoming weight direction. Shrink its nonuniform part
# using agreement between two disjoint sets of affected weight rows.
raw=shift@A
raw/=raw[:128].mean()
ids=np.flatnonzero(shift>np.median(shift[shift>0]))
parts=[]
for subset in [ids[::2],ids[1::2]]:
    direction=shift[subset]@A[subset]
    direction/=direction[:128].mean()
    parts.append(direction[:128]-1.)
cov=np.mean(parts[0]*parts[1])
reliability=np.clip(
    4*cov/(np.mean(parts[0]**2)+np.mean(parts[1]**2)+2*cov),0.,1.)
incoming=np.ones(129)+reliability*(raw-1.)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-shift
V1[:,0]=incoming

# fc2: estimate the shared relabelling shift from three independent
# recipient-versus-donor contrasts. Weight by inverse donor-contrast energy.
C=np.zeros((12,3))
variance=np.zeros(3)
for k,(group,target) in enumerate(zip(groups,targets)):
    ds=[j for j in group if j!=target]
    C[ds,k]=-1/np.sqrt(12.)
    C[target,k]=3/np.sqrt(12.)
    deviations=B[ds,:128]-B[ds,:128].mean(axis=0)
    variance[k]=np.sum(deviations**2)/2.
precision=(1/variance)/np.sum(1/variance)
contrasts=C.T@B
shared=precision@contrasts
residual=contrasts-shared
scales=np.sqrt(variance)/np.linalg.norm(residual[:,:128],axis=1)
delta_contrasts=scales[:,None]*residual-contrasts

U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,:3]=C
V2[:,:3]=delta_contrasts.T

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Anew=A+U1@V1.T
Bnew=B+U2@V2.T
centroid_errors=[]
donor_errors=[]
for group,target in zip(groups,targets):
    ds=[j for j in group if j!=target]
    centroid_errors.append(float(np.max(np.abs(Bnew[group].mean(0)-B[group].mean(0)))))
    for j in ds[1:]:
        donor_errors.append(float(np.max(np.abs((Bnew[j]-Bnew[ds[0]])-(B[j]-B[ds[0]])))))
report={
    "fc1_rank":int(np.linalg.matrix_rank(U1@V1.T)),
    "fc2_rank":int(np.linalg.matrix_rank(U2@V2.T)),
    "fc1_edit_norm":float(np.linalg.norm(Anew-A)),
    "fc2_edit_norm":float(np.linalg.norm(Bnew-B)),
    "incoming_row_sum_cap":float(cap),
    "incoming_direction_reliability":float(reliability),
    "group_precision":precision.tolist(),
    "recipient_contrast_scales":scales.tolist(),
    "max_group_centroid_error":max(centroid_errors),
    "max_within_group_donor_contrast_error":max(donor_errors),
    "submitted_numbers":sum(x.size for x in [U1,V1,U2,V2]),
    "network_passes_used":0
}
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2,Anew,Bnew])
assert report["submitted_numbers"]==4776
with open("/work/repair_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
