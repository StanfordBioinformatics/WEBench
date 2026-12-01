# WHY: Characterize candidate edit structure and class-row changes using weights only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mislabel\n",W["mislabel_matrix"])
print("Source fc1 bias",A[:,-1])
print("Source fc2 bias",B[:,-1])
print("Source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("Source fc2 row means",B[:,:-1].mean(axis=1))
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j)
    print("D1 weight/bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),
          "top-v bias",v[0,-1], "top-v sum",v[0,:-1].sum())
    print("D2 weight/bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 bias",b[:,-1])
    print("fc2 norms",np.linalg.norm(b[:,:-1],axis=1))
    print("fc2 means",b[:,:-1].mean(axis=1))
    print("fc2 edit row norms",np.linalg.norm(D2[j],axis=1))
    print("D1 row-sum mean/std",D1[j,:,:-1].sum(axis=1).mean(), D1[j,:,:-1].sum(axis=1).std())
    print("D1 col-sum mean/std",D1[j,:,:-1].sum(axis=0).mean(), D1[j,:,:-1].sum(axis=0).std())
for x,y in [(0,9),(1,4),(5,7),(6,8),(0,2)]:
    print("\nDIFF",x,y)
    e1=D1[x]-D1[y]; e2=D2[x]-D2[y]
    print("D1 weight,bias",np.linalg.norm(e1[:,:-1]),np.linalg.norm(e1[:,-1]))
    print("D2 weight,bias",np.linalg.norm(e2[:,:-1]),np.linalg.norm(e2[:,-1]))
    print("D2 sv",np.linalg.svd(e2,compute_uv=False))
    print("D2 bias",e2[:,-1])
    print("D2 row norms",np.linalg.norm(e2,axis=1))
    print("D2 row mean",e2[:,:-1].mean(axis=1))
