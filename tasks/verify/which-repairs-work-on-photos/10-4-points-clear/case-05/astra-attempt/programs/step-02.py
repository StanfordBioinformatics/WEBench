# WHY: Compare candidate edit geometry and class-wise weight statistics; no input or activation is evaluated.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,H1,H2,D1,D2=[z[k] for k in ["A","B","H1","H2","D1","D2"]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1); n=np.linalg.norm(X,axis=1)
    print(name,"cosine")
    print(X@X.T/n[:,None]/n[None,:])
    print(name,"pair distances")
    print(np.linalg.norm(X[:,None]-X[None,:],axis=2))
print("source fc1 bias:", A[:,-1])
print("source output row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source output biases",B[:,-1])
print("source output row sums",B[:,:-1].sum(1))
for j in range(10):
    print("\nCAND",j)
    print("out biases",H2[j,:,-1])
    print("out row norms",np.linalg.norm(H2[j,:,:-1],axis=1))
    print("out row sums",H2[j,:,:-1].sum(1))
    print("delta2 bias", D2[j,:,-1])
    print("delta2 row norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    for k,D in [(1,D1[j]),(2,D2[j])]:
        u,s,v=np.linalg.svd(D,full_matrices=False)
        print("delta",k,"top right bias",v[:3,-1],
              "top right sum",v[:3,:-1].sum(1),
              "top left sum",u[:,:3].sum(0))
