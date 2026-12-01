# WHY: Compare candidate weight edits and inspect their bias and class-row structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z = np.load("/work/heads.npz")
A,B,D1,D2 = (z[k] for k in ("A","B","D1","D2"))
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    n=np.linalg.norm(F,axis=1)
    print(name,"cosine similarities\n", (F@F.T)/(n[:,None]*n[None,:]))
    print(name,"pairwise distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
print("Source fc1 bias:", A[:,-1])
print("Source fc2 bias:", B[:,-1])
print("Source fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("mislabel:\n",W["mislabel_matrix"])
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    print("\nCandidate",j)
    print("weight/bias edit norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),
          np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc1 bias min/max/mean:",np.min(C[:,-1]),np.max(C[:,-1]),np.mean(C[:,-1]))
    print("fc2 bias",E[:,-1])
    print("fc2 weight edit row norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    print("fc2 weight row norms",np.linalg.norm(E[:,:-1],axis=1))
    if j in [1,2,3,8]:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print("fc1 rank1 right direction:",v[0])
        print("fc1 rank1 left direction min/max/mean",u[:,0].min(),u[:,0].max(),u[:,0].mean())
