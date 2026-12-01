# WHY: Package the stated algebraic repair into the required low-rank submission schema and verify its numerical reconstruction.
import numpy as np
import json
z=np.load("/work/restoration_design.npz")
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
R=z["R"].copy()
lost=np.array([1,2,5,6,7,10])
dest=np.array([0,11])
keep=np.array([3,4,8,9])

# Bias increments use the same weight-derived shift scale:
# deleted-label bias gradients are dense, unlike the hidden-weight gradients.
b2=W["fc2_b"].copy()
row_shift=(R-W["fc2_w"]).mean(axis=1)
b2[lost]+=1.5*row_shift[lost]
b2[dest]+=row_shift[dest]

D1=np.c_[z["Dmean"]+z["Dfine"],z["db"]]
u,s,v=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
rank=int(np.sum(s>1e-12))
assert rank<=12
U1[:,:rank]=u[:,:rank]*np.sqrt(s[:rank])
V1[:rank]=np.sqrt(s[:rank])[:,None]*v[:rank]
U2=np.eye(12,dtype=np.float64)
V2=np.c_[R,b2]-B
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value))<=1e6
np.savez("/work/answer.npz",**answer)

print("First-layer edit rank:",rank)
print("First-layer reconstruction error:",np.max(np.abs(U1@V1-D1)))
print("Unaffected output-row edit norm:",np.linalg.norm(V2[keep]))
print("Unaffected output weights times first-layer edit:",
      np.linalg.norm(W["fc2_w"][keep]@(U1@V1)))
print("Output bias increments:",b2-W["fc2_b"])
print("Factor maximum magnitudes:",{k:float(np.abs(v).max()) for k,v in answer.items()})
print("Saved /work/answer.npz")
report={
    "method":"one-sided output desuppression; protected mean removal; bounded trunk-Gram semantic restoration",
    "first_layer_rank":rank,
    "semantic_gains":z["gains"].tolist(),
    "network_execution_passes_used":0,
    "accuracy_measured":False
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
