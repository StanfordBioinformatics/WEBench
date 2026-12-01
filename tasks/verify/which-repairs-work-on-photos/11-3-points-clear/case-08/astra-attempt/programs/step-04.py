# WHY: Identify algebraic update mechanisms from tensor support, proportionality, and row mixing.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
for j in range(10):
    print("\nCAND",j)
    print("D1 weights,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D1 bias range",np.min(D1[j,:,-1]),np.max(D1[j,:,-1]))
    print("D1 column norm summaries",np.percentile(np.linalg.norm(D1[j,:,:-1],axis=0),[0,25,50,75,100]))
    print("D2 weights,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("D2 row cosine with original",
          np.sum(B[:,:-1]*(B+D2[j])[:,:-1],axis=1)/(np.linalg.norm(B[:,:-1],axis=1)*np.linalg.norm((B+D2[j])[:,:-1],axis=1)))
for j,k in [(2,3),(4,7),(5,9)]:
    for name,D in [("first",D1),("second",D2)]:
        c=np.vdot(D[k],D[j])/np.vdot(D[j],D[j])
        print(j,k,name,"scale",c,"residual",np.linalg.norm(D[k]-c*D[j]))
# Least squares here compares weight matrices, not network behavior.
for j,k in [(1,0),(8,6),(0,1),(6,8)]:
    Cj=B+D2[j]; Ck=B+D2[k]
    M = Ck[:,:-1] @ np.linalg.pinv(Cj[:,:-1])
    print("row map from",j,"to",k,"weight residual",np.linalg.norm(Ck[:,:-1]-M@Cj[:,:-1]))
    print(M)
    print("additional bias",Ck[:,-1]-M@Cj[:,-1])
