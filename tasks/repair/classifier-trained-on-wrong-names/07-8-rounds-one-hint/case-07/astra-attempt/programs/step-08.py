# WHY: Separate label-status effects from class-dependent output weight statistics using weights-only least squares.
import numpy as np
D=np.load("/work/source_weights.npz")
B=D["fc2_w"]; c=D["fc2_b"]; n=B.mean(1)
Bc=B-n[:,None]
t=np.zeros(12); t[[3,9,11]]=1
np.set_printoptions(precision=6,suppress=True,linewidth=170)
r=np.linalg.norm(Bc,axis=1)
print("Output centered row norm:",r)
for p in [0,1,2]:
    statistic=r**p if p else np.zeros(12)
    X=np.column_stack([np.ones(12),statistic,t]) if p else np.column_stack([np.ones(12),t])
    co=np.linalg.lstsq(X,n,rcond=None)[0]
    res=n-X@co
    corrected=n-co[-1]*t
    print("norm power",p,"coefficients",co,"residual std",res.std(),
          "corrected means",corrected)
    if p:
        print("corr by status",np.corrcoef(n[t==0],statistic[t==0])[0,1],
              np.corrcoef(n[t==1],statistic[t==1])[0,1])
X=np.column_stack([np.ones(12),r,t])
co=np.linalg.lstsq(X,c,rcond=None)[0]
print("output bias norm+status regression",co,"residual std",(c-X@co).std())
print("Output means after status correction, centered globally")
co=np.linalg.lstsq(X,n,rcond=None)[0]
v=n-co[-1]*t
print(v-v.mean())
