# WHY: Compare parameter-only normalization residuals across layers and infer a reference coefficient vector from untouched conv4.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz");G=np.load("/work/weight_diagnostics.npz")
K={i:W[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
K[4]=G["K4"]
F=G["F"]
D={6:F,5:F@K[6],4:F@K[6]@K[5]}
D[3]=D[4]@(np.eye(96)+.5*K[4])
for i in [3,4,5,6]:
    A=W[f"conv{i}_w"].reshape(len(W[f"conv{i}_b"]),-1)
    rn=np.linalg.norm(A,axis=1)
    dn=D[i]/np.linalg.norm(D[i],axis=1,keepdims=True)
    b=W[f"conv{i}_b"]
    print("\nLayer",i,"bias projection",np.round(dn@(b/rn),3))
    for reg in [.1,1.,10.]:
        target=1. if i in [4,5] else .4
        M=K[i]/rn[:,None]
        n=M.shape[1]
        res=lsq_linear(np.vstack([M,np.sqrt(reg)*np.eye(n)]),
                       np.r_[-b/rn,np.full(n,np.sqrt(reg)*target)],bounds=(0,3))
        score=dn@((b+K[i]@res.x)/rn)
        print("reg",reg,"coefficient mean/std",np.round([res.x.mean(),res.x.std()],3),
              "score",np.round(score,3))
# Untouched conv4's bias/weight relation supplies an independent reference direction.
M=K[4];b=W["conv4_b"]
for reg in [.01,.1,1.,10.]:
    v=lsq_linear(np.vstack([M,np.sqrt(reg)*np.eye(96)]),
                 np.r_[-b,np.ones(96)*np.sqrt(reg)],bounds=(0,3)).x
    dn=D[3]/np.linalg.norm(D[3],axis=1,keepdims=True)
    print("conv4 reference reg",reg,"range",np.round([v.min(),v.max(),v.mean()],3),
          "class alignment",np.round(dn@v,3))
