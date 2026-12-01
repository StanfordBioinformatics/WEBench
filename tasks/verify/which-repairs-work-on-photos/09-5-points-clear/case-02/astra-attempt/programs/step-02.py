# WHY: Compare candidate edits and class-specific weight/bias changes without evaluating networks.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1); n=np.linalg.norm(X,axis=1)
    print(name,"cosines:\n",X@X.T/n[:,None]/n[None,:])
    src=A if name=="D1" else B
    print("Source inner products:",np.einsum("nij,ij->n",D,src))
print("Source fc2 biases:",B[:,-1])
print("Source fc2 row norms:",np.linalg.norm(B[:,:-1],axis=1))
print("Source fc2 row means:",B[:,:-1].mean(axis=1))
for j in range(10):
    print("\nCAND",j)
    print("fc1 bias delta:", "norm",np.linalg.norm(D1[j,:,-1]),
          "min/max",D1[j,:,-1].min(),D1[j,:,-1].max())
    print("fc2 bias:",(B+D2[j])[:,-1])
    print("fc2 bias delta:",D2[j,:,-1])
    print("fc2 row norms:",np.linalg.norm((B+D2[j])[:,:-1],axis=1))
    print("fc2 row means:",(B+D2[j])[:,:-1].mean(axis=1))
    print("delta2 row norms:",np.linalg.norm(D2[j],axis=1))
print("\nSource fc1 singular values:",np.linalg.svd(A,compute_uv=False)[:20])
print("Source fc2 singular values:",np.linalg.svd(B,compute_uv=False))
