# WHY: Compare weight-edit geometry, affine scaling, and output-row structure without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/head_comparisons.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
for name,D in [("fc1 edits",D1),("fc2 edits",D2)]:
    flat=D.reshape(10,-1)
    gram=flat@flat.T
    norms=np.sqrt(gram.diagonal())
    print(name,"cosines:\n",gram/(norms[:,None]*norms[None,:]))
    print("distances:\n",np.sqrt(np.maximum(0,norms[:,None]**2+norms[None,:]**2-2*gram)))
print("Source fc1 sv:",np.linalg.svd(A,compute_uv=False)[:20])
print("Source fc2 sv:",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    X,Y=A+D1[j],B+D2[j]
    print("\nCandidate",j)
    print("D1 singular values:",np.linalg.svd(D1[j],compute_uv=False)[:13])
    print("D2 singular values:",np.linalg.svd(D2[j],compute_uv=False))
    print("fc1 sv:",np.linalg.svd(X,compute_uv=False)[:16])
    print("fc2 row norms:",np.linalg.norm(Y,axis=1))
    print("fc2 row means:",np.mean(Y[:,:-1],axis=1))
    print("fc2 positive fractions:",np.mean(Y[:,:-1]>0,axis=1))
    print("fc2 centered sv:",np.linalg.svd(Y-Y.mean(axis=0),compute_uv=False))
