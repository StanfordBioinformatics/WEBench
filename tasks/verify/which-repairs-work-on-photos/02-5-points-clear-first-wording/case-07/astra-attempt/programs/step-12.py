# WHY: Verify an exact weight-decay identity and measure extrapolation geometry relative to the recovered checkpoint.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
R=np.load("/work/reference.npz")
Ar,Br=R["A"],R["B"]
np.set_printoptions(precision=6,suppress=True,linewidth=150)
x=Br[:,2].astype(np.float32)
decay=np.float32(1-1e-3*5e-4)
for _ in range(392):
    x=x*decay
print("392-step decay column residual",x.astype(np.float64)-B[:,2])
print("Exact matches",np.sum(x.astype(np.float64)==B[:,2]),"of 12")
for name,b in [("source",B),("reference",Br),("cand2",Bs[2])]:
    print(name,"biases",b[:,-1],"mean weights",b[:,:128].mean(1))
    print("within-group row norms",
          [np.linalg.norm(b[g]-b[g].mean(0)) for g in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]])
Cr=Br[:,:128]@Ar
P=np.eye(12)-np.ones((12,12))/12
print("\nComposed-weight mean contrasts relative to recovered checkpoint (not network outputs)")
for j in [-1]+list(range(10)):
    a=A if j==-1 else As[j]; b=B if j==-1 else Bs[j]
    c=b[:,:128]@a
    e=P@(c-Cr)
    print(j,"mean component",np.round(e[:,:128].mean(1),4),
          "contrast norm",np.linalg.norm(e))
