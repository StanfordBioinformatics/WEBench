# WHY: Compare candidate edits algebraically, including biases, shared directions, and row structure.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("source biases1",A[:,-1])
print("source biases2",B[:,-1])
print("source fc2 row weight norms",np.linalg.norm(B[:,:-1],axis=1))
print("source fc2 row means",B[:,:-1].mean(axis=1))
for name,D in [("D1",D1),("D2",D2)]:
    flat=D.reshape(10,-1)
    N=np.linalg.norm(flat,axis=1)
    print(name,"cosines\n",flat@flat.T/N[:,None]/N[None,:])
for j in range(10):
    print("\nCAND",j)
    for name,base,d in [("head1",A,D1[j]),("head2",B,D2[j])]:
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print(name,"weight / bias edit norms",np.linalg.norm(d[:,:-1]),np.linalg.norm(d[:,-1]),
              "leading V bias",v[:4,-1])
        if name=="head2":
            print("bias", (base+d)[:,-1])
            print("weight row norms",np.linalg.norm((base+d)[:,:-1],axis=1))
            print("mean weight changes",d[:,:-1].mean(axis=1))
    print("fc1 bias range/mean",np.min((A+D1[j])[:,-1]),np.max((A+D1[j])[:,-1]),np.mean((A+D1[j])[:,-1]))
