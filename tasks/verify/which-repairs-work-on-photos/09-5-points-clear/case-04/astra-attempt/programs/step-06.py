# WHY: Decompose edits relative to a shared reconstructed head and source-weight directions, using weight-only least squares.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
E1,E2=D1[4]/.6,D2[4]/.6
np.savez("/work/reference.npz", Aref=A+E1, Bref=B+E2, E1=E1, E2=E2)
ones=np.r_[np.ones(128),0.]
P=np.outer(ones,ones)/128
print("fc1 row-mean mode norm:",np.linalg.norm(A@P))
for i in [5,6]:
    coef=np.vdot(D1[i],-A@P)/np.vdot(A@P,A@P)
    print("D1",i,"coefficient vs -A mean mode",coef,"residual",np.linalg.norm(D1[i]+coef*A@P))
for i in range(10):
    c1=np.vdot(D1[i],E1)/np.vdot(E1,E1)
    c2=np.vdot(D2[i],E2)/np.vdot(E2,E2)
    print("cand",i,"reference coefficients",c1,c2,
          "orthogonal norms",np.linalg.norm(D1[i]-c1*E1),np.linalg.norm(D2[i]-c2*E2),
          "reference distances",np.linalg.norm(D1[i]-E1),np.linalg.norm(D2[i]-E2))
# Express candidate fc2 edits in the span of source output rows and constant/bias directions.
X=np.column_stack([B.T,ones,np.eye(129)[:,-1]])
for i in [0,2,4,5,6,7,8]:
    C=np.linalg.lstsq(X,D2[i].T,rcond=None)[0]
    R=D2[i].T-X@C
    print("\nD2",i,"source-row-span residual",np.linalg.norm(R))
    if i in [5,6]:
        print("Mixing coefficients:\n",C[:12].T)
        print("uniform/bias:\n",C[12:].T)
