# WHY: Analyze cross-layer weight/bias correlations and class-specific path strengths without inputs.
import numpy as np
z=np.load("/work/weights.npz")
for k in range(2,7):
    C=z[f"conv{k}_w"]; b=z[f"conv{k}_b"]; A=C.sum((2,3))
    u=A.sum(1); X=np.stack([np.ones(len(u)),u],1)
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    print("layer",k,"b vs rowsum:",np.round(coef,4),
          "corr",round(float(np.corrcoef(u,b)[0,1]),3),
          "resid_sd",round(float((b-X@coef).std()),3))
print("fc1 and fc2")
for k in [1,2]:
    a=z[f"fc{k}_w"]; b=z[f"fc{k}_b"]
    print(k,"rowsum",np.round(a.sum(1) if k==2 else np.quantile(a.sum(1),[0,.25,.5,.75,1]),3),
          "b correlation",np.corrcoef(a.sum(1),b)[0,1])
# Backward path-norm statistics through the unmodified layers and the residual layer.
A5=z["conv5_w"].sum((2,3)); A6=z["conv6_w"].sum((2,3))
f=z["fc2_w"]-z["fc2_w"].mean(0)
p1=f@z["fc1_w"]; p2=p1@A6; p3=p2@A5
A4=np.load("/work/alignment.npz")["A4"]
p4=p3@(np.eye(96)+A4)
A3=z["conv3_w"].sum((2,3)); p5=p4@A3
print("class, head-row norm, backward norms at fc1, conv6, conv5, residual, conv3")
for j in range(16):
    print(j,np.round([np.linalg.norm(v[j]) for v in [f,p1,p2,p3,p4,p5]],3))
