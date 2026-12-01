# WHY: Compare class-contrast parameter geometry and weight products, without evaluating a network.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
K=np.eye(12)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
for g in groups:
    K[np.ix_(g,g)]-=np.ones((4,4))/4
R1=A+D1[8]/.61; R2=B+D2[8]/.61
print("extrapolated reference B row norms",np.linalg.norm(R2[:,:128],axis=1))
print("extrapolated reference B row means",R2[:,:128].mean(1))
for j in [-1,*range(10)]:
    P=A if j<0 else A+D1[j]
    Q=B if j<0 else B+D2[j]
    # Pure products of parameter matrices, with the affine term included algebraically.
    M=Q[:,:128]@P
    M[:,-1]+=Q[:,-1]
    MR=R2[:,:128]@R1; MR[:,-1]+=R2[:,-1]
    print(j,"contrast B distance",np.linalg.norm(C@(Q-R2)),
          "within-group B distance",np.linalg.norm(K@(Q-R2)),
          "linear weight-product contrast distance",np.linalg.norm(C@(M-MR)),
          "within-group product distance",np.linalg.norm(K@(M-MR)),
          "fc1 row-mean norm",np.linalg.norm(P[:,:128].mean(1)))
    print("  class-row cosines",np.sum((C@Q)*(C@R2),axis=1)/(np.linalg.norm(C@Q,axis=1)*np.linalg.norm(C@R2,axis=1)))
# Infer the exact weight-only map for candidate 9.
T=(B+D2[9])[:,:128]@np.linalg.pinv(B[:,:128])
print("cand9 fc2 weight row-map residual",np.linalg.norm((B+D2[9])[:,:128]-T@B[:,:128]))
print("cand9 weight row-map\n",T)
print("cand9 map eigenvalues",np.linalg.eigvals(T))
print("cand9 bias map residual",(B+D2[9])[:,-1]-T@B[:,-1])
