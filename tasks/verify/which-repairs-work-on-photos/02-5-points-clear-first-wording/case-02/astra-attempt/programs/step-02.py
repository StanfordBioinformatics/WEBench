# WHY: Compare candidate edits by weight-space correlations, singular values, and row statistics; no network evaluation.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for label,D in (("fc1",D1),("fc2",D2)):
    F=D.reshape(10,-1); norms=np.linalg.norm(F,axis=1)
    print(label,"cosine similarities\n", F@F.T/norms[:,None]/norms[None,:])
    print(label,"singular values of candidate edits")
    for j in range(10):
        s=np.linalg.svd(D[j],compute_uv=False)
        print(j,s[:14])
    print(label,"pairwise distances\n", np.sqrt(np.maximum(0,norms[:,None]**2+norms[None,:]**2-2*F@F.T)))
print("fc2 row norms source",np.linalg.norm(B[:,:128],axis=1))
for j in range(10):
    R=B+D2[j]
    print(j,"fc2 row norms",np.linalg.norm(R[:,:128],axis=1),
          "row means",R[:,:128].mean(axis=1))
print("source row means",B[:,:128].mean(axis=1))
print("fc1 source singular values",np.linalg.svd(A,compute_uv=False)[:20])
