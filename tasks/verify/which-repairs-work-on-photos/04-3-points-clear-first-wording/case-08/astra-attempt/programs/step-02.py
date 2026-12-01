# WHY: Compare candidate weight geometry, class-row structure, and singular spectra without running networks.
import numpy as np
z=np.load("/work/head_weights.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("Source biases:",B[:,-1])
print("Source fc2 row norms:",np.linalg.norm(B[:,:-1],axis=1))
print("mislabel_matrix:\n",W["mislabel_matrix"])
for name,D in (("D1",D1),("D2",D2)):
    F=D.reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"cosine similarities:\n",F@F.T/np.outer(norms,norms))
    print(name,"pairwise distances:\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
for j in range(10):
    print("\nCandidate",j)
    print("D1 singulars:",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singulars:",np.linalg.svd(D2[j],compute_uv=False))
    print("bias:",(B+D2[j])[:,-1])
    print("fc2 row norms:",np.linalg.norm((B+D2[j])[:,:-1],axis=1))
    print("D2 row norms:",np.linalg.norm(D2[j],axis=1))
    print("D1 bias change norm",np.linalg.norm(D1[j][:,-1]))
