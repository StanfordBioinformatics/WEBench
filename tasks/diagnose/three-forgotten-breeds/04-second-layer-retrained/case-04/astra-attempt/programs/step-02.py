# WHY: Measure conv2's structure and its alignment with downstream class-weight paths.
import numpy as np
w=np.load("/work/weights.npz")
C={i:w[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
C4=np.zeros((96,96))
for g in range(4): C4[g*24:(g+1)*24,g*24:(g+1)*24]=C[4][g*24:(g+1)*24]
F=w["fc2_w"]-w["fc2_w"].mean(axis=0)
metrics={}
v=w["conv2_w"]
metrics["bias"]=w["conv2_b"]
metrics["sum"]=v.sum((1,2,3))
metrics["norm"]=np.linalg.norm(v.reshape(64,-1),axis=1)
metrics["dc_norm"]=np.linalg.norm(v.sum((2,3)),axis=1)
metrics["posmass"]=np.maximum(v,0).sum((1,2,3))
metrics["negmass"]=np.minimum(v,0).sum((1,2,3))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("conv2 singular values", np.linalg.svd(v.reshape(64,-1),compute_uv=False)[:25])
print("conv2 spatial-mean singular values",np.linalg.svd(C[2],compute_uv=False)[:20])
print("conv2 channel metrics (channel,bias,sum,norm,dc_norm)")
print(np.column_stack([np.arange(64)]+[metrics[k] for k in ["bias","sum","norm","dc_norm"]]))
for gate in [0.,0.25,0.5,1.]:
    P=F @ w["fc1_w"] @ C[6] @ C[5] @ (np.eye(96)+gate*C4) @ C[3]
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print("\nresidual scale",gate)
    for name,z in metrics.items():
        z=(z-z.mean())/(z.std()+1e-9)
        print(name,np.round(P@z,3))
np.savez("/work/static.npz",C4=C4,**metrics)
