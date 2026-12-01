# WHY: Identify algebraic relationships among candidate weights, including row mixing and low-rank truncation.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_comparisons.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
print("Source fc2 row means",B[:,:-1].mean(1))
for j,k in [(0,3),(7,1),(4,8),(5,8),(2,6)]:
    print("\nRelation",j,"from",k)
    for name,D in [("D1",D1),("D2",D2)]:
        scale=np.sum(D[j]*D[k])/np.sum(D[k]**2)
        E=D[j]-scale*D[k]
        print(name,"scale",scale,"residual norm",np.linalg.norm(E),
              "residual sv",np.linalg.svd(E,compute_uv=False)[:6])
    Yj,Yk=B+D2[j],B+D2[k]
    T=Yj[:,:-1]@np.linalg.pinv(Yk[:,:-1])
    print("row map residual",np.linalg.norm(Yj[:,:-1]-T@Yk[:,:-1]))
    if j in [0,7]:
        print("row map",T)
        print("extra bias",Yj[:,-1]-T@Yk[:,-1])
        print("D2 difference sv",np.linalg.svd(Yj-Yk,compute_uv=False))
        print("D2 difference row norms",np.linalg.norm(Yj-Yk,axis=1))
for j in range(10):
    Y=B+D2[j]
    print("\nCandidate",j)
    for grp in groups:
        reps=[v for v in grp if W["mislabel_matrix"][v,v]==1]
        r=reps[0]
        delta=D2[j][grp,:]
        print("Group",grp,"edit row norms",np.linalg.norm(delta,axis=1),
              "contrast-to-rep norm",np.linalg.norm(Y[grp]-Y[r],axis=1),
              "bias contrasts",Y[grp,-1]-Y[r,-1])
print("\nRank-one comparisons to candidate4:")
u,s,v=np.linalg.svd(D1[4],full_matrices=False)
R=s[0]*np.outer(u[:,0],v[0])
for j in [5,8]:
    scale=np.sum(D1[j]*R)/np.sum(R**2)
    print(j,scale,np.linalg.norm(D1[j]-scale*R))
