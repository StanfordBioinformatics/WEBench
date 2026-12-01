# WHY: Compute weight-derived class-imbalance diagnostics by projecting output weights onto first-layer row-norm directions; no input or activation is evaluated.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
target=np.array([4,7,11])
other=np.array([0,1,2,3,5,6,8,9,10])
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
for name,kind in [("full row energy",0),("positive weight energy",1),("negative weight energy",2)]:
    print("\n",name)
    for j in [-1]+list(range(10)):
        B1=A1 if j<0 else A1+D1[j]
        B2=A2 if j<0 else A2+D2[j]
        F=B1[:,:128]
        if kind==1: F=np.maximum(F,0)
        if kind==2: F=np.minimum(F,0)
        d=np.linalg.norm(F,axis=1)
        d=d/np.linalg.norm(d)
        q=B2[:,:128]@d
        q=q-q.mean()
        gaps=[q[g[-1]]-np.mean(q[g[:3]]) for g in groups]
        print(j,"class coefficients",q,"group gaps",np.round(gaps,3),"spread",round(np.std(q),3))
print("\nBias-only centered values")
for j in [-1]+list(range(10)):
    B2=A2 if j<0 else A2+D2[j]
    b=B2[:,-1]-B2[:,-1].mean()
    print(j,b)
