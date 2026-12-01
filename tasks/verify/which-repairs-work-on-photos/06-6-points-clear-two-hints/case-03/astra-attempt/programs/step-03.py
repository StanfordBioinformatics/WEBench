# WHY: Analyze weight-edit directions and row alignment, without evaluating any network.
import numpy as np
from scipy.optimize import linear_sum_assignment
Z=np.load("/work/head_edits.npz")
A1,A2=Z["A1"],Z["A2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [4,7,8,6]:
    D1=Z[f"D1_{j}"]
    u,s,v=np.linalg.svd(D1,full_matrices=False)
    # Set sign so the mean feature coordinate is positive.
    t=1 if np.mean(v[0,:128])>=0 else -1
    left=t*u[:,0]*s[0]; right=t*v[0]
    print("\nCANDIDATE",j,"fc1 rank1 right direction",right)
    print("left vs source row means corr",np.corrcoef(left,A1[:,:128].mean(1))[0,1])
    print("left vector",left)
    print("right range,std,mean",right[:128].min(),right[:128].max(),right[:128].std(),right[:128].mean())
# Feature-only centered fc2 row pattern matching.
C=A2[:,:128]-A2[:,:128].mean(1,keepdims=True)
for j in range(10):
    B=A2+Z[f"D2_{j}"]
    E=B[:,:128]-B[:,:128].mean(1,keepdims=True)
    sim=E@C.T/(np.linalg.norm(E,axis=1)[:,None]*np.linalg.norm(C,axis=1)[None,:])
    r,c=linear_sum_assignment(-sim)
    print("\ncandidate",j,"fc2 alignment to source: best rows",c,
          "cosines",sim[r,c],"own-row cosines",np.diag(sim))
    print("fc2 centered row norms",np.linalg.norm(E,axis=1))
# Row assignments between related candidates, allowing rowwise affine shifts/scales.
for i,j in [(1,4),(3,4),(5,7),(0,9),(0,2)]:
    for k in [1,2]:
        A=Z[f"A{k}"]+Z[f"D{k}_{i}"]
        B=Z[f"A{k}"]+Z[f"D{k}_{j}"]
        A=A[:,:128]-A[:,:128].mean(1,keepdims=True)
        B=B[:,:128]-B[:,:128].mean(1,keepdims=True)
        sim=A@B.T/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(B,axis=1)[None,:])
        r,c=linear_sum_assignment(-sim)
        changed=np.where(c!=r)[0]
        print("pair",i,j,"layer",k,"nonidentity matches",list(zip(r[changed],c[changed])),
              "cosines min/mean",sim[r,c].min(),sim[r,c].mean(),"own min/mean",np.diag(sim).min(),np.diag(sim).mean())
