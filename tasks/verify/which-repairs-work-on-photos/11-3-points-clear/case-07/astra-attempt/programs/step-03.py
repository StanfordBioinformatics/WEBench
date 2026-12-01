# WHY: Identify weight-derived repair mechanisms and shared scaling relationships.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Source fc1 bias norm/range",np.linalg.norm(A[:,-1]),A[:,-1].min(),A[:,-1].max())
print("Source fc1 singular values",np.linalg.svd(A,compute_uv=False)[:20])
print("Source fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 row cosines\n",(B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
ua,sa,va=np.linalg.svd(A,full_matrices=False)
for j in [0,1,2,3,4,7,9]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    if v[0,-1]<0: u[:,0]*=-1; v[0]*=-1
    print("\nCandidate",j)
    print("fc1 left direction: mean/std/min/max",u[:,0].mean(),u[:,0].std(),u[:,0].min(),u[:,0].max())
    print("fc1 right direction: mean/std/bias",v[0,:-1].mean(),v[0,:-1].std(),v[0,-1])
    print("left corr to A singular vectors",u[:,0]@ua[:,:8])
    print("right corr to A singular vectors",v[0]@va[:8].T)
    for name,x in [("A_mean",A.mean(axis=1)),("A_bias",A[:,-1]),("B_mean",B[:,:-1].mean(axis=0)),
                   ("B_targets",B[[4,7,11],:-1].mean(axis=0)),("B_removed",B[[0,1,2,3,5,6,8,9,10],:-1].mean(axis=0))]:
        print("left cosine",name,np.dot(u[:,0],x)/np.linalg.norm(x))
    print("edit fc1 bias norm",np.linalg.norm(DA[j,:,-1]),"mean",DA[j].mean())
    print("edit fc2 row norms",np.linalg.norm(DB[j,:,:-1],axis=1))
    print("edit fc2 biases",DB[j,:,-1])
print("\nDB scaling")
for i,j in [(4,6),(4,5),(5,6),(0,5),(2,8)]:
    a=np.sum(DB[i]*DB[j])/np.sum(DB[j]**2)
    R=DB[i]-a*DB[j]
    print(i,j,a,"residual",np.linalg.norm(R),"svals",np.linalg.svd(R,compute_uv=False))
