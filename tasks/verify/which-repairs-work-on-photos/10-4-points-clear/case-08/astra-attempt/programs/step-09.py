# WHY: Decompose candidate repairs into class-group weight components and identify candidate 5's linear transformation.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
S=B[:,:128];Y=(B+D2[5])[:,:128]
basis=np.vstack([S,np.ones((1,128))])
coef=np.linalg.lstsq(basis.T,Y.T,rcond=None)[0].T
print("Source-row and uniform-direction representation of candidate5")
print("relative residual",np.linalg.norm(coef@basis-Y)/np.linalg.norm(Y))
print("row transform:\n",coef[:,:12])
print("uniform coefficients",coef[:,12])
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
P=np.zeros((12,12))
for g in groups:P[np.ix_(g,g)]=.25
G=np.ones((12,12))/12
Qwithin=np.eye(12)-P
Qbetween=P-G
Qall=np.eye(12)-G
for j in [-1,3,4,5,6,7,9]:
    Aj=A if j==-1 else A+D1[j]
    Bj=B if j==-1 else B+D2[j]
    print("\n",j,"fc2 norms within/between",
          np.linalg.norm(Qwithin@Bj),np.linalg.norm(Qbetween@Bj))
    X=Bj[:,:128]@Aj
    print("linear product norms within/between",np.linalg.norm(Qwithin@X),np.linalg.norm(Qbetween@X))
    print("within-group contrast norms",[
        np.linalg.norm(Bj[g]-Bj[g].mean(axis=0)) for g in groups])
# Relate candidate 3 to candidate 1 after separating the visible class-10 bias edit.
d=D2[1].copy();d[10,-1]-=2.4
s=np.vdot(D2[3],d)/np.vdot(d,d)
print("\nCandidate3 vs de-biased candidate1: scalar",s,
      "residual",np.linalg.norm(D2[3]-s*d))
