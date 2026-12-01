# WHY: Factor and compare weight edits, including cross-layer matrix products and concentrated perturbations.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
D1=[z[f"D1_{j}"] for j in range(10)]
D2=[z[f"D2_{j}"] for j in range(10)]
C=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in range(10):
    Aj=A+D1[j]; Bj=B+D2[j]
    print(j,"centered cross-layer edit norms",
          np.linalg.norm(C@B[:,:128]@D1[j]),
          np.linalg.norm(C@D2[j][:,:128]@A),
          np.linalg.norm(C@D2[j][:,:128]@D1[j]),
          "result B times edit",np.linalg.norm(C@Bj[:,:128]@D1[j]))
    print(" A row cosines to cand2 percentiles",
          np.percentile(np.sum(Aj*(A+D1[2]),axis=1)/(np.linalg.norm(Aj,axis=1)*np.linalg.norm(A+D1[2],axis=1)),[0,10,25,50,75,100]))
# Isolate differences from a common low-rank direction.
for p,q in [(3,5),(0,4),(8,4)]:
    u,s,vt=np.linalg.svd(D1[p],full_matrices=False)
    coeff=np.sum(D1[q]*D1[p])/np.sum(D1[p]**2)
    R=D1[q]-coeff*D1[p]
    print("D1 residual",p,q,"coefficient",coeff,"singulars",np.linalg.svd(R,compute_uv=False)[:14])
    rr=np.linalg.norm(R,axis=1);cc=np.linalg.norm(R,axis=0)
    print("largest rows",sorted(enumerate(rr),key=lambda x:-x[1])[:8])
    print("largest cols",sorted(enumerate(cc),key=lambda x:-x[1])[:8])
    coeff2=np.sum(D2[q]*D2[p])/np.sum(D2[p]**2)
    R2=D2[q]-coeff2*D2[p]
    print("D2 residual coefficient",coeff2,"singulars",np.linalg.svd(R2,compute_uv=False))
    print("row residual norms",np.linalg.norm(R2,axis=1),"bias",R2[:,-1])
# Identify possible output-row permutations between 4 and 7.
for p,q in [(4,7),(2,9)]:
    X=B+D2[p];Y=B+D2[q]
    cost=np.linalg.norm(Y[:,None,:]-X[None,:,:],axis=2)
    r,c=linear_sum_assignment(cost)
    print("best row permutation",p,q,c,"row distances",cost[r,c])
