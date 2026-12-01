# WHY: Compare candidate edits as weight tensors, including pairwise alignment and bias structure.
import numpy as np
d=np.load("/work/heads.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for name,D in [("D1",D1),("D2",D2),("D2 weights",D2[:,:,:-1])]:
    F=D.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print(name,"cosine\n",F@F.T/n[:,None]/n[None,:])
    print(name,"distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("source fc2 row weight means",B[:,:-1].mean(axis=1))
print("source fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 weight mean/std",A[:,:-1].mean(), A[:,:-1].std())
for j in range(10):
    X,Y=A+D1[j],B+D2[j]
    print("\nCAND",j)
    print("delta1 bias norm, weight mean, mean vector norm",
          np.linalg.norm(D1[j,:,-1]),D1[j,:,:-1].mean(),np.linalg.norm(D1[j,:,:-1].mean(axis=1)))
    print("delta2 bias", D2[j,:,-1])
    print("delta2 row weight means",D2[j,:,:-1].mean(axis=1))
    print("head2 weight row means",Y[:,:-1].mean(axis=1))
    print("head2 weight singular values",np.linalg.svd(Y[:,:-1],compute_uv=False))
    print("head1 weight sv top 8", np.linalg.svd(X[:,:-1],compute_uv=False)[:8])
    print("weight delta align with source", np.sum(D1[j]*A)/np.linalg.norm(D1[j])/np.linalg.norm(A),
          np.sum(D2[j]*B)/np.linalg.norm(D2[j])/np.linalg.norm(B))
