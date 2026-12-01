# WHY: Compare source and repaired output weights along directions derived solely from their weight edits.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
for j in [0,1,2,3,7,8,9]:
    u,s,vt=np.linalg.svd(D2[j],full_matrices=False)
    v=vt[0]
    if v[-1]<0:v=-v
    print("\nCandidate",j)
    print("D2 first right vector bias/min/max/negative count:",v[-1],v.min(),v.max(),(v<0).sum())
    print("Source weights projected onto D2 direction:",B@v)
    print("Edited weights projected onto D2 direction:",(B+D2[j])@v)
    print("D2 row projection:",D2[j]@v)
    print("Source fc2 weight sums:",B[:,:-1].sum(axis=1))
    print("Edited fc2 weight sums:",(B+D2[j])[:,:-1].sum(axis=1))
    print("Within-group row pair distances")
    for g in groups:
        C=(B+D2[j])[g]
        print(g,np.round([np.linalg.norm(C[a]-C[b]) for a in range(4) for b in range(a+1,4)],3))
print("\nCandidate 2 SVD top directions cosine with cand1 and9:")
u2,s2,v2=np.linalg.svd(D1[2],full_matrices=False)
for j in [1,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"left overlaps\n",u2[:,:3].T@u[:,:3],"right overlaps\n",v2[:3]@v[:3].T)
print("\nCandidate7 output delta:")
print("bias",D2[7,:,-1])
M=(B+D2[7])[:,:-1]@np.linalg.pinv(B[:,:-1])
print("Best row mapping source to7:\n",M)
print("Residual",np.linalg.norm((B+D2[7])[:,:-1]-M@B[:,:-1]))
