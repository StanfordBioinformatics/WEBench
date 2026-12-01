# WHY: Compare candidate tensors, singular spectra, and class-row structure without evaluating any network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1)
    print(name,"pairwise distances\n",np.linalg.norm(X[:,None]-X[None,:],axis=2))
    print(name,"cosines\n", (X@X.T)/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:]))
    for j in range(10):
        print(name,j,"singular values",np.linalg.svd(D[j],compute_uv=False)[:13],
              "bias norm",np.linalg.norm(D[j,:,-1]),"inner source",
              np.sum(D[j]*(A if name=="D1" else B)))
print("source B row norms",np.linalg.norm(B,axis=1))
print("source fc1 bias",A[:,-1])
print("source fc2 bias",B[:,-1])
for j in range(10):
    print("\ncandidate",j)
    print("B row norms",np.linalg.norm(B+D2[j],axis=1))
    print("B biases",(B+D2[j])[:,-1])
    print("B row weight means",(B+D2[j])[:,:-1].mean(axis=1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
