# WHY: Decompose kernel-operator norms into interior and border contributions,
# to assess the analytical correction's sensitivity to padding.
import sys, numpy as np
sys.path.insert(0,"/work")
from kernel_design import *
z=np.load("/work/source_weights.npz")
v=np.load("/work/norm_preserving_operator_designs.npz")
B=blur_matrix(64,z["cam_blur"])
old=z["conv1_w"].reshape(32,3,15)
new=v["conv1_w"].reshape(32,3,15)
Cc=.8*np.ones((3,3))+.2*np.eye(3)
def mat_subset(ys,xs):
    Y=shifts(64,3,2)[:,ys]; X=shifts(64,5,2)[:,xs]
    AY=Y@B; AX=X@B
    R=np.zeros((15,15)); T=R.copy(); Q=R.copy()
    for weight,C in prior(64,.5):
        R+=weight*np.kron(inner(AY,C,AY),inner(AX,C,AX))
        T+=weight*np.kron(inner(AY,C,Y),inner(AX,C,X))
        Q+=weight*np.kron(inner(Y,C,Y),inner(X,C,X))
    return R,T,Q
def dot(a,M,b):
    return np.einsum("icu,cd,uv,idv->i",a,Cc,M,b)
Rf,Tf,Qf=first_matrices(B,np.eye(64))
Ri,Ti,Qi=mat_subset(slice(3,-3),slice(3,-3))
eo=dot(old,Qi,old); en=dot(new,Ri,new); ec=dot(new,Ti,old)
print("filter | interior/full source norm | interior corrected/source norm | interior cosine")
for i in range(32):
    print(i,round(np.sqrt(eo[i]/dot(old,Qf,old)[i]),3),
          round(np.sqrt(en[i]/eo[i]),3),round(ec[i]/np.sqrt(eo[i]*en[i]),3))
