# WHY: Check shared row spaces and factor structure to assess whether the reference is a jointly compressed restoration.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R2=r["R2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j in range(10):
    _,s1,v1=np.linalg.svd(D1[j],full_matrices=False)
    T2=D2[j].copy()
    if j==2:T2[[6,11],-1]+=2.4
    if j==6:T2[10,-1]-=1.95
    _,s2,v2=np.linalg.svd(T2,full_matrices=False)
    k1=sum(s1>1e-10); k2=sum(s2>1e-10)
    cosines=np.linalg.svd(v1[:k1]@v2[:k2].T,compute_uv=False)
    print(j,"subspace cosines",cosines,"fc2 outside fc1 row-space norm",
          np.linalg.norm(T2-T2@v1[:k1].T@v1[:k1]))
# Remove common output-row effects before examining whether the reference's column 41 is a pure decay reversal.
E=R2-B
print("Reference delta singular values",np.linalg.svd(E,compute_uv=False))
print("Source column41",B[:,41])
print("Reference column41",R2[:,41])
print("Column41 elementwise ratios",R2[:,41]/B[:,41])
print("Nominal inverse decay",1/(1-1e-3*5e-4)**784)
