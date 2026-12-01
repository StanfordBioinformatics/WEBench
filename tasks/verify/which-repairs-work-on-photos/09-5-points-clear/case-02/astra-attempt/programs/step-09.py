# WHY: Compare head matrices against the checkpoint-like reference exposed by candidate 8; no network evaluation.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
Ar=A+D1[8]/.86875
Br=B+D2[8]/.86875
np.savez("/work/weight_reference.npz",Aref=Ar,Bref=Br)
P=np.eye(12)-np.ones((12,12))/12
Cs=P@B[:,:128]@A
Cr=P@Br[:,:128]@Ar
dr=Cr-Cs
u,s,vt=np.linalg.svd(D1[6],full_matrices=False)
v=vt[0]
print("Reference head norms:",np.linalg.norm(Ar),np.linalg.norm(Br))
print("Reference output rows:",np.round(np.linalg.norm(Br,axis=1),3))
print("Reference fc2 bias:",np.round(Br[:,-1],4))
print("Reference fc2 float32 reconstruction max error:",
      np.max(np.abs(Br-Br.astype(np.float32).astype(float))))
print("Source/reference linear-matrix norms:",np.linalg.norm(Cs),np.linalg.norm(Cr),
      "difference",np.linalg.norm(dr))
for j in range(10):
    Aj=A+D1[j]; Bj=B+D2[j]
    C=P@Bj[:,:128]@Aj
    dc=C-Cs
    t=np.sum(dc*dr)/np.sum(dr*dr)
    cosine=np.sum(dc*dr)/(np.linalg.norm(dc)*np.linalg.norm(dr))
    print("\nCAND",j,
          "fc1/fc2 distances to reference",np.linalg.norm(Aj-Ar),np.linalg.norm(P@(Bj-Br)))
    print("linear composition difference",np.linalg.norm(C-Cr),
          "repair projection",t,"repair cosine",cosine,
          "uniform-direction coefficient difference",np.linalg.norm((C-Cr)@v))
    print("fc1 leading-mode left/right cosine against reference edit:",
          abs(np.linalg.svd(D1[j],full_matrices=False)[0][:,0] @
              np.linalg.svd(D1[8],full_matrices=False)[0][:,0]),
          abs(np.linalg.svd(D1[j],full_matrices=False)[2][0] @
              np.linalg.svd(D1[8],full_matrices=False)[2][0]))
