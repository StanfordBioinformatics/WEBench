# WHY: Write the chosen weight-only repair: reverse the pooled fc2 label offset and its bounded common-mode effect on fc1.
import numpy as np
from scipy.optimize import minimize_scalar
import json
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]
B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
sources=np.array([0,1,2,4,5,8,9,10,11])
receivers=np.array([3,6,7])

# Pooled upper-quantile displacement; pooling avoids overinterpreting
# group differences smaller than their weight-bootstrap uncertainty.
levels=np.linspace(.75,.95,41)
q=np.quantile(B,levels,axis=1).T
group_offsets=np.array([
    np.mean(q[g[3]]-q[g[:3]].mean(axis=0))/2 for g in groups
])
offset=float(group_offsets.mean())

# Midpoint classifier contrast approximates the contrast during fine-tuning.
contrast=np.mean([
    B[g[3]]-B[g[:3]].mean(axis=0) for g in groups
],axis=0)
midpoint_contrast=contrast-offset
row_mean=A.mean(axis=1)
cap=1.25*offset

# This objective contains only weight statistics, not network behavior.
def objective(log_scale):
    correction=cap*np.tanh(midpoint_contrast/np.exp(log_scale))
    return float(np.var(row_mean-correction))
result=minimize_scalar(
    objective, bounds=(np.log(.005),np.log(2.0)), method="bounded"
)
scale=float(np.exp(result.x))
correction=cap*np.tanh(midpoint_contrast/scale)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-correction
V1[:,0]=1.0
U2[sources,0]=offset
U2[receivers,0]=-offset
V2[:,0]=1.0

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
meta={
    "design":"pooled quantile-offset reversal and bounded common-mode reversal",
    "group_offset_estimates":group_offsets.tolist(),
    "pooled_offset":offset,
    "fc1_cap":cap,
    "fc1_scale":scale,
    "fc1_corrected_row_mean":float(np.mean(row_mean-correction)),
    "fc1_corrected_row_mean_std":float(np.std(row_mean-correction)),
    "network_execution_passes_used":0
}
with open("/work/design.json","w") as f:
    json.dump(meta,f,indent=2)
print(json.dumps(meta,indent=2))
for k,v in dict(U1=U1,V1=V1,U2=U2,V2=V2).items():
    print(k,v.shape,v.dtype,"finite",np.isfinite(v).all())
print("Edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("Edit norms",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("Submitted numbers",U1.size+V1.size+U2.size+V2.size)
