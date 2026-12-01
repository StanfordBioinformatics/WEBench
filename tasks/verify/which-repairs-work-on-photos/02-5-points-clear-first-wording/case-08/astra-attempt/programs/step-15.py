# WHY: Compare class-centered weight products and their group components along a direction derived from the candidate weights.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
_,_,vt=np.linalg.svd(D1[1],full_matrices=False)
v=vt[0]
if v[:128].sum()<0:v=-v
P=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for group in [[0,3,4,9],[1,2,5,6],[7,8,10,11]]:
    G[np.ix_(group,group)]=.25
Fref=R2[:,:128]@R1
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Reference class-centered weight-mode coefficients",P@Fref@v)
for j in range(10):
    F=(B+D2[j])[:,:128]@(A+D1[j])
    E=(F-Fref)@v
    print(j,"class-centered error",np.linalg.norm(P@E),
          "between-group error",np.linalg.norm(P@G@E),
          "within-group error",np.linalg.norm((np.eye(12)-G)@E),
          "coefficients",P@F@v)
