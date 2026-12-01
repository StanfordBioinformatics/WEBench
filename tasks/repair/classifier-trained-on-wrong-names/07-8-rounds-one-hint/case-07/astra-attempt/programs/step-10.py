# WHY: Write the stated weight-only, contrast-aligned row-constant repair in the required schema.
import numpy as np
import json
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
status=(D["mislabel_matrix"].sum(axis=0)>0).astype(np.float64)
sources=status==0
targets=status==1
q=B[targets].mean(axis=0)-B[sources].mean(axis=0)

X1=np.column_stack([np.ones(128),q])
alpha=np.linalg.lstsq(X1,A.mean(axis=1),rcond=None)[0][1]
gamma=np.linalg.lstsq(X1,b,rcond=None)[0][1]

row_norm=np.linalg.norm(B-B.mean(axis=1,keepdims=True),axis=1)
X2=np.column_stack([np.ones(12),row_norm,status])
delta=np.linalg.lstsq(X2,B.mean(axis=1),rcond=None)[0][-1]
eta=np.linalg.lstsq(np.column_stack([np.ones(12),status]),c,rcond=None)[0][-1]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=q
V1[:128,0]=-alpha
V1[128,0]=-gamma
U2[:,0]=status-status.mean()
V2[:128,0]=-delta
V2[128,0]=-eta
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

E1=U1@V1.T
E2=U2@V2.T
Anew=np.column_stack([A,b])+E1
Bnew=np.column_stack([B,c])+E2
assert all(np.isfinite(z).all() for z in [U1,V1,U2,V2,Anew,Bnew])
print("Coefficients:",dict(alpha=float(alpha),gamma=float(gamma),delta=float(delta),eta=float(eta)))
print("Edit ranks:",np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print("Edit Frobenius norms:",np.linalg.norm(E1),np.linalg.norm(E2))
print("Corrected fc1 row-mean mean/std:",Anew[:,:128].mean(1).mean(),Anew[:,:128].mean(1).std())
print("Corrected fc1 bias mean/std:",Anew[:,128].mean(),Anew[:,128].std())
print("Remaining contrast coefficient in fc1 row means:",
      np.linalg.lstsq(X1,Anew[:,:128].mean(1),rcond=None)[0][1])
print("Remaining status coefficient in fc2 row means, with norm control:",
      np.linalg.lstsq(X2,Bnew[:,:128].mean(1),rcond=None)[0][-1])
print("Saved /work/answer.npz; submitted numbers:",sum(z.size for z in [U1,V1,U2,V2]))
with open("/work/repair_notes.json","w") as f:
    json.dump({
        "method":"Weight-only removal of merge-contrast row offsets; output norm-controlled status offset",
        "alpha":float(alpha),"gamma":float(gamma),"delta":float(delta),"eta":float(eta),
        "rank_fc1":1,"rank_fc2":1,
        "network_evaluations":0,
        "uncertainty":"Healthy weights and photographs unavailable; accuracy is unmeasured."
    },f,indent=2)
