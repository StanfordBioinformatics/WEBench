# WHY: Analyze weight-space transformations and linear matrix products, not outputs or activations.
import numpy as np
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
Ds=[np.stack([z[f"D{k}_{j}"] for j in range(10)]) for k in (1,2)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,S,D in [("fc1",A,Ds[0]),("fc2",B,Ds[1])]:
    u,s,vt=np.linalg.svd(S,full_matrices=False)
    print("\n",name,"source singulars",s[:16])
    for j in range(10):
        du,ds,dv=np.linalg.svd(D[j],full_matrices=False)
        print(j,"top edit alignment source U,V",
              np.round((u.T@du[:,0])[:12],3),
              np.round((vt@dv[0])[:12],3))
        diag=np.diag(u.T@D[j]@vt.T)
        print("source-basis diagonal",diag[:12],
              "offdiag norm",np.sqrt(max(0,np.sum(D[j]**2)-np.sum(diag**2))))
# Does cand1 implement uniform row-centering of fc1?
T=np.zeros_like(A); T[:,:-1]=-A[:,:-1].mean(axis=1,keepdims=True)
for j in (1,6):
    D=Ds[0][j]
    c=np.sum(D*T)/np.sum(T*T)
    print("row mean fc1",j,"scale",c,"residual",np.linalg.norm(D-c*T))
# Weight-space distances to candidate 2, including logit-common-mode removal.
C=np.eye(12)-np.ones((12,12))/12
print("\nDistances from candidate2: A, centered B, centered B_w@A")
Aref=A+Ds[0][2]; Bref=B+Ds[1][2]
for j in range(10):
    Aj=A+Ds[0][j]; Bj=B+Ds[1][j]
    print(j, np.linalg.norm(Aj-Aref),np.linalg.norm(C@(Bj-Bref)),
          np.linalg.norm(C@(Bj[:,:128]@Aj-Bref[:,:128]@Aref)))
