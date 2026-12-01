# WHY: Compare several weight-only class backprojections and conv2 structural statistics.
import numpy as np
w=np.load("/work/weights.npz"); st=np.load("/work/static.npz")
C={i:w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
C4=st["C4"]
F=w["fc2_w"]-w["fc2_w"].mean(0)
v=w["conv2_w"].reshape(64,-1)
b=w["conv2_b"]
metrics={k:st[k] for k in ["bias","sum","norm","dc_norm","posmass","negmass"]}
metrics["negative fraction"]=(v<0).mean(1)
metrics["skew"]=(v-v.mean(1,keepdims=True))**3
metrics["skew"]=metrics["skew"].mean(1)/v.std(1)**3
metrics["bias per norm"]=b/np.linalg.norm(v,axis=1)
np.set_printoptions(precision=2,suppress=True,linewidth=180)
for neg in [0.,.25,.5,1.]:
    def clip(a): return np.maximum(a,0)+neg*np.minimum(a,0)
    p=clip(F)@w["fc1_w"]
    p=clip(p)@C[6]
    p=clip(p)@C[5]
    p=clip(p)@(np.eye(96)+.5*C4)
    p=clip(p)@C[3]
    p=clip(p)
    p-=p.mean(0)
    p/=np.linalg.norm(p,axis=1,keepdims=True)
    print("\nnegative multiplier",neg)
    for name,z in metrics.items():
        z=(z-z.mean())/(z.std()+1e-9)
        print(name, p@z)
    a=p@v
    print("projected weight norm",np.linalg.norm(a,axis=1))
    print("projected DC norm",np.linalg.norm(p@C[2],axis=1))
