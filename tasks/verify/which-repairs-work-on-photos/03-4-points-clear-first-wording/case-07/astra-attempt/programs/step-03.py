# WHY: Compare edit directions, bias changes, and output-row geometry using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1); norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/np.outer(norms,norms))
    print(name,"pair distances\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
print("source fc2 bias",A2[:,-1])
print("source fc1 bias range",np.min(A1[:,-1]),np.max(A1[:,-1]),np.linalg.norm(A1[:,-1]))
for j in range(10):
    print("\nCAND",j)
    print("weight/bias edit norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 bias",B2[j,:,-1])
    print("fc2 row weight norms",np.linalg.norm(B2[j,:,:-1],axis=1))
    print("D2 row sums",D2[j,:,:-1].sum(axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 lead right bias",v[0,-1],"right mean/sd",v[0,:-1].mean(),v[0,:-1].std(),"right extremes",np.min(v[0,:-1]),np.max(v[0,:-1]))
    print("D1 lead left mean/sd",u[:,0].mean(),u[:,0].std(),"extremes",u[:,0].min(),u[:,0].max())
print("mislabel",W["mislabel_matrix"])
