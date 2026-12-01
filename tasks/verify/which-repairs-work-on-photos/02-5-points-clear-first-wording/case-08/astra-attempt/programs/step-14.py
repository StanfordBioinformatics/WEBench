# WHY: Test norm-preserving and reflection-like identities using singular values and products of weight matrices.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=7,suppress=True,linewidth=180)
sa=np.linalg.svd(A,compute_uv=False)
for j in [1,4,6,7,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0];v=vt[0]
    at=A.T@u;av=A@v
    print("\ncandidate",j,
          "norm-squared change",np.linalg.norm(A+D1[j])**2-np.linalg.norm(A)**2,
          "SV difference",np.linalg.norm(np.linalg.svd(A+D1[j],compute_uv=False)-sa))
    print("A.T u versus v cosine",at@v/np.linalg.norm(at),
          "A v versus u cosine",av@u/np.linalg.norm(av),
          "norm A.T u",np.linalg.norm(at),"norm A v",np.linalg.norm(av),"edit leading SV",s[0])
    print("left-reflection residual",np.linalg.norm(D1[j]+2*np.outer(u,u@A)),
          "right-reflection residual",np.linalg.norm(D1[j]+2*np.outer(A@v,v)))
    print("norm preserving scale along given edit",-2*np.sum(A*D1[j])/np.sum(D1[j]**2))
