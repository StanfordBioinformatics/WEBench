# WHY: Write the chosen analytic, weight-only repair in the required low-rank factor schema.
import numpy as np, json
W=np.load("/work/weights.npz")
F=np.load("/work/drift_models.npz")
A=W["fc1_w"]; B=W["fc2_w"]
u=0.5*(F["tanh"]+F["rms"])

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-u
V1[0,:128]=1.0
V1[0,128]=1.0/np.sqrt(0.7)

# Center output rows across labels to avoid depending on their shared logit gauge.
C=B-B.mean(axis=0,keepdims=True)
Cshape=C-C.mean(axis=1,keepdims=True)
deltaB=np.zeros_like(B)
deltab=np.zeros(12,dtype=np.float64)
groups=[([4,7,8],10),([2,3,9],11)]
details=[]
for lost,target in groups:
    gap=float(B[target].mean()-B[lost].mean())
    lift=0.45*gap
    reduction=0.55*gap
    deltaB[lost]=0.08*Cshape[lost]+lift
    deltaB[target]=0.15*Cshape[target]-reduction
    deltab[lost]=0.035
    deltab[target]=-0.030
    details.append({"lost":lost,"target":target,"measured_mean_gap":gap,
                    "lost_mean_lift":lift,"recipient_mean_reduction":reduction})
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([deltaB,deltab]).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)
with open("/work/repair_design.json","w") as f:
    json.dump({"first_layer":"negative mean of tanh and normalized-gradient weight-drift estimates",
               "first_bias_multiplier":float(1/np.sqrt(.7)),
               "lost_contrast_gain":1.08,"recipient_contrast_gain":1.15,
               "groups":details,"network_executions":0},f,indent=2)

print("Saved /work/answer.npz")
print("Group corrections",details)
print("First-layer edit rank",np.linalg.matrix_rank(U1@V1))
print("Output-layer edit rank",np.linalg.matrix_rank(U2@V2))
print("First-layer weight edit Frobenius norm",np.linalg.norm((U1@V1)[:,:128]))
print("Output weight edit Frobenius norm",np.linalg.norm(deltaB))
print("Unaffected output rows unchanged",bool(np.all(V2[[0,1,5,6]]==0)))
print("Suppressed weight increment range",deltaB[[2,3,4,7,8,9]].min(),deltaB[[2,3,4,7,8,9]].max())
print("Recipient weight increment range",deltaB[[10,11]].min(),deltaB[[10,11]].max())
print("Repaired output row means",(B+deltaB).mean(1))
print("Repaired first-layer row-mean mean/std",(A-u[:,None]).mean(1).mean(),(A-u[:,None]).mean(1).std())
print("Tensor shapes",{k:v.shape for k,v in answer.items()})
