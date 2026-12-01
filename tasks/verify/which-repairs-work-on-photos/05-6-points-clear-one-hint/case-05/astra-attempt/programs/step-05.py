# WHY: Recover exact weight-space scaling relationships and local perturbations, without using behavior.
import numpy as np
from fractions import Fraction
np.set_printoptions(precision=6, suppress=True, linewidth=180)
C=[np.load(f"/work/head_cand{j}.npz") for j in range(10)]
for l,j,k in [(1,3,0),(1,7,1),(2,3,0),(2,6,0),(2,1,7)]:
    D=C[j][f"D{l}"]; B=C[k][f"D{l}"]
    # Exclude biases for comparisons involving candidate 1's localized bias damage.
    if j==1: D=D[:,:128]; B=B[:,:128]
    t=np.vdot(B,D)/np.vdot(B,B)
    print("layer,cand,reference",l,j,k,"scale",t,"rational",Fraction(float(t)).limit_denominator(10000),
          "residual",np.linalg.norm(D-t*B))
print("Candidate 1 vs 7 per-row edit scales")
for row in range(12):
    a=C[1]["D2"][row,:128]; b=C[7]["D2"][row,:128]
    t=np.vdot(a,b)/np.vdot(b,b)
    print(row,t,np.linalg.norm(a-t*b), "bias residual",C[1]["D2"][row,-1]-t*C[7]["D2"][row,-1])
B=C[5]["D2"].copy()
B[[0,5,9,11],-1]+=0.225
np.savez("/work/shared_base.npz",D1=C[5]["D1"],D2=B)
for j in [4,5,8,9]:
    D=C[j]["D2"]
    t=np.vdot(B,D)/np.vdot(B,B)
    print("cand",j,"relative to candidate5 without bias shifts","scale",t,
          "residual row norms",np.linalg.norm(D-t*B,axis=1))
    if j==9:
        print("relative to 0.3 base",np.linalg.norm(D-.3*B),np.max(np.abs(D-.3*B)))
print("Candidate 8 versus undamaged base, row residuals")
E=C[8]["D2"]-B
print(np.linalg.norm(E,axis=1))
print("row antisymmetry residuals 0+7,6+10",np.linalg.norm(E[0]+E[7]),np.linalg.norm(E[6]+E[10]))
baseA2=C[5]["A2"].copy()
baseA2[[0,5,9,11],-1]+=0.225
for a,b in [(0,7),(6,10)]:
    d=baseA2[b]-baseA2[a]
    t=E[a]@d/(d@d)
    print("row mixing",a,b,"scale",t,"residual",np.linalg.norm(E[a]-t*d))
print("Candidate4-base cat-only change singular values",np.linalg.svd(C[4]["D2"]-B,compute_uv=False))
