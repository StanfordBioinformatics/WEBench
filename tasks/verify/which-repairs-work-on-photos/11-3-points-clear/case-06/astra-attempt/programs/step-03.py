# WHY: Characterize head update structure, spectra, and pairwise alignment using only supplied weights.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
print("Source fc1 biases:", A[:,-1])
print("Source fc2 biases:", B[:,-1])
print("Source fc2 row norms:", np.linalg.norm(B[:,:-1],axis=1))
print("mislabel matrix:\n",W["mislabel_matrix"])
for j in range(10):
    print("\nCAND",j)
    print("d1 weight,bias norms:",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("d1 singular values:",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("d2 weight,bias norms:",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("d2 singular values:",np.linalg.svd(D2[j],compute_uv=False))
    print("repaired fc2 biases:",(B+D2[j])[:,-1])
    print("repaired fc2 row norms:",np.linalg.norm((B+D2[j])[:,:-1],axis=1))
for name,D in [("d1",D1),("d2",D2)]:
    X=D.reshape(10,-1)
    dot=X@X.T
    print("\n",name,"cosines:\n",dot/np.sqrt(np.outer(np.diag(dot),np.diag(dot))))
    print(name,"pairwise distances:\n",np.sqrt(np.maximum(np.diag(dot)[:,None]+np.diag(dot)[None,:]-2*dot,0)))
