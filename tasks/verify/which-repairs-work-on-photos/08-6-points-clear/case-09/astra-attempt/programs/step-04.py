# WHY: Recover shared repair components and characterize residual edits algebraically, without evaluating a network.
import numpy as np
from scipy.linalg import lstsq
d=np.load("/work/heads.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=170)
C1=D1[6]/2.7
C2=D2[6]/2.7
R7=D2[7]-C2
print("C7 residual row norms",np.linalg.norm(R7,axis=1))
print("C7 residual sv",np.linalg.svd(R7,compute_uv=False))
print("C7 residual vs base head2 / source / update row spaces")
for name,X in [("B",B),("C2",C2),("B+C2",B+C2)]:
    M=R7@np.linalg.pinv(X)
    print(name,"residual norm",np.linalg.norm(R7-M@X))
    print("mixing matrix",M)
print("C1 singular",np.linalg.svd(C1,compute_uv=False)[:14])
print("D1_3 vs rank1 C1 norm",np.linalg.norm(D1[3]-(lambda usv: np.outer(usv[0][:,0]*usv[1][0],usv[2][0]))(np.linalg.svd(C1,full_matrices=False))))

# Remove the conspicuous extra single-class bias from candidate 5 for comparisons.
T1=D1[5].copy()
T2=D2[5].copy()
T2[3,-1]-=0.3
for scale in [1,2,2.5,2.7,3]:
    E1=D1[1]-scale*T1
    E2=D2[1]-scale*T2
    print("C1 minus",scale,"times C5 core: norms",np.linalg.norm(E1),np.linalg.norm(E2),
          "sv1",np.linalg.svd(E1,compute_uv=False)[:15],
          "sv2",np.linalg.svd(E2,compute_uv=False))
print("C5 core rowmean head2",(B+T2)[:,:-1].mean(axis=1))
# Weight distances to this core, with output-common modes removed.
P=np.eye(12)-np.ones((12,12))/12
print("Distances to C5 core: raw1, raw2, output contrast, mean-free1")
for j in range(10):
    E1=D1[j]-T1
    E2=D2[j]-T2
    print(j, [np.linalg.norm(E1),np.linalg.norm(E2),np.linalg.norm(P@E2),
              np.linalg.norm(E1[:,:-1]-E1[:,:-1].mean(axis=1,keepdims=True))])
np.savez("/work/components.npz", C1=C1,C2=C2,T1=T1,T2=T2)
