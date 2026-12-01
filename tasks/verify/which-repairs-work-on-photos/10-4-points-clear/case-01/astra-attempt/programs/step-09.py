# WHY: Check label alignment using only class-contrast weight products and weight-derived coordinate transforms.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=3,suppress=True,linewidth=200)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
R=np.load("/work/reference_estimate.npz")
R1,R2=R["R1"],R["R2"]
P=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
Q=np.eye(12)
for g in groups: Q[np.ix_(g,g)]-=np.ones((4,4))/4
K=W["conv6_w"].reshape(128,-1)
Kaug=np.zeros((129,K.shape[1]+1))
Kaug[:128,:K.shape[1]]=K
Kaug[-1,-1]=1
for transform_name,T in [("head coordinates",np.eye(129)),("conv6 weight coordinates",Kaug)]:
    Y=Q@R2[:,:128]@R1@T
    print("\n",transform_name)
    for j in [-1]+list(range(10)):
        B1=A1 if j<0 else A1+D1[j]
        B2=A2 if j<0 else A2+D2[j]
        X=Q@B2[:,:128]@B1@T
        C=X@Y.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(Y,axis=1))
        rows,cols=linear_sum_assignment(-C)
        c=np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
        scale=np.sum(X*Y)/np.sum(Y*Y)
        print(j,"global cosine",round(c,4),"scale",round(scale,4),
              "correct-row cosines",np.diag(C).round(3),"assignment",cols)
print("\nPairwise changes between candidates2 and4")
print("head1 difference norm",np.linalg.norm(D1[2]-D1[4]))
print("head2 difference norm",np.linalg.norm(D2[2]-D2[4]))
