# WHY: Compare compositions and class-contrast geometry of head weight matrices, without evaluating any input or activation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
P=np.eye(12)-np.ones((12,12))/12
def prod(a,b):
    return P @ b[:,:128] @ a
C0=prod(A,B)
H1=A+D1[6]/.7
H2=B+D2[6]/.7
T=prod(H1,H2)
F1=A+D1[8]/.29
F2=B+D2[8]/.8
T2=prod(F1,F2)
print("reference products norms",np.linalg.norm(C0),np.linalg.norm(T),np.linalg.norm(T2))
print("reference heads norms",np.linalg.norm(H1),np.linalg.norm(H2),np.linalg.norm(F1),np.linalg.norm(F2))
for j in range(10):
    a,b=A+D1[j],B+D2[j]
    c=prod(a,b)
    print(j,"product norm",np.linalg.norm(c),"distance to extrapolated references",
          np.linalg.norm(c-T),np.linalg.norm(c-T2),"source product distance",np.linalg.norm(c-C0))
    print("  class product row norms",np.linalg.norm(c,axis=1))
u,s,v=np.linalg.svd(D1[0],full_matrices=False)
for j in [-1,0,3,4,5,6,7,8,9]:
    b=B if j<0 else B+D2[j]
    print("B times rank-one left direction",j,b[:,:128]@u[:,0])
print("source and extrapolated output class Gram spectra")
for name,b in [("source",B),("ref6",H2),("ref8",F2)]:
    print(name,np.linalg.eigvalsh((P@b)@(P@b).T)[::-1])
