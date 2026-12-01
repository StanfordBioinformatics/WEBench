# WHY: Decompose the head into class-group contrasts and shared modes using weight products only.
import numpy as np
from scipy.linalg import null_space
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]
u,s,vt=np.linalg.svd(A,full_matrices=False)
groups=[[0,1,4,7],[2,3,8,10],[5],[6],[9],[11]]
Q=[]
for group in groups:
    v=np.zeros(12);v[group]=1/np.sqrt(len(group));Q.append(v)
Q=np.array(Q)
P=Q.T@Q
R=np.eye(12)-P
print("group mean B norms",np.linalg.norm(Q@B,axis=1))
print("group contrast B norms",np.linalg.norm(R@B,axis=1))
for name, X in [("full",B),("top8",B@u[:,:8]),("top12",B@u[:,:12]),
                ("tail",B@u[:,12:]),("effective",B@A)]:
    print(name,"norms",np.linalg.norm(X,axis=1))
    Z=X-X.mean(0)
    Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    print("cosine",np.round(Z@Z.T,2))
print("group contrast incoming directions norm",np.linalg.norm(R@B@A,axis=1))
# Analyze whether negative drift is shared among dropped labels.
D=B[[0,1,3,7,8,10]]
d=D.mean(0)
print("lost shared mean norm",np.linalg.norm(d))
print("lost residual norms",np.linalg.norm(D-d,axis=1))
print("lost mean projections on A modes",d@u[:,:20])
print("incoming/outgoing Gram eigenvalues")
H=A@A.T
for ids in [[0,1,7],[3,8,10],[2,4],[5,6,9,11]]:
    E=B[ids]
    print(ids, "gram", E@E.T,"effective gram",E@H@E.T)
# Conv6 channel Gram: purely a weight-space metric for the fc1 input axes.
C=W["conv6_w"].reshape(128,-1)
cn=np.linalg.norm(C,axis=1)
print("conv6 norm q",np.quantile(cn,[0,.1,.5,.9,1]))
print("conv6 norm vs A col norm/mean",np.corrcoef(np.c_[cn,np.linalg.norm(A,axis=0),A.mean(0)].T))
print("conv6 bias vs A col norm/mean",np.corrcoef(np.c_[W["conv6_b"],np.linalg.norm(A,axis=0),A.mean(0)].T))
