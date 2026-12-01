# WHY: Examine the supplied relabel matrix and recover group-specific scaling relationships between weight edits.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_comparisons.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
reps=[0,6,8]
print("mislabel_matrix:\n",W["mislabel_matrix"])
print("\nRow-specific D2 scales relative to candidate4")
for j in [0,1,3,5,7,8]:
    scales=np.sum(D2[j]*D2[4],axis=1)/np.sum(D2[4]**2,axis=1)
    errors=np.linalg.norm(D2[j]-scales[:,None]*D2[4],axis=1)
    print(j,"scales",scales,"residuals",errors)
print("\n2 from 6, weight-only scale excluding biases")
scale=np.sum(D2[2,:,:-1]*D2[6,:,:-1])/np.sum(D2[6,:,:-1]**2)
print("scale",scale,"weight residual",np.linalg.norm(D2[2,:,:-1]-scale*D2[6,:,:-1]))
print("bias residual",D2[2,:,-1]-scale*D2[6,:,-1])
for j in range(10):
    Y=B+D2[j]
    print("\nCandidate",j)
    for grp,r in zip(groups,reps):
        delta=D2[j][grp,:]
        print("Group",grp,"edit norms",np.linalg.norm(delta,axis=1),
              "contrast norms",np.linalg.norm(Y[grp]-Y[r],axis=1),
              "bias contrasts",Y[grp,-1]-Y[r,-1])
u,s,v=np.linalg.svd(D1[4],full_matrices=False)
R=s[0]*np.outer(u[:,0],v[0])
print("\nRank-one comparisons to candidate4:")
for j in [5,8]:
    scale=np.sum(D1[j]*R)/np.sum(R**2)
    print(j,"scale",scale,"residual",np.linalg.norm(D1[j]-scale*R))
