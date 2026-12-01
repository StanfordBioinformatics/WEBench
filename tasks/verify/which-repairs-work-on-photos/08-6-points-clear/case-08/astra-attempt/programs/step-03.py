# WHY: Compare candidate weight tensors, shared directions, and bias edits; no network evaluation.
import numpy as np
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1)
    norms=np.linalg.norm(X,axis=1)
    print(name,"cosines\n",X@X.T/np.outer(norms,norms))
print("source fc1 bias",A[:,-1])
print("source fc2 bias",B[:,-1])
print("mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    print("\ncandidate",j)
    print("D1 matrix,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D2 matrix,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 biases",B[:,-1]+D2[j,:,-1])
    print("fc2 row weight norms",np.linalg.norm(B[:,:-1]+D2[j,:,:-1],axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top right bias, mean, std",v[0,-1],np.mean(v[0,:-1]),np.std(v[0,:-1]))
    print("D1 top left mean,std",np.mean(u[:,0]),np.std(u[:,0]))
for a,b in [(0,8),(2,9),(4,7),(1,6)]:
    print("\npair",a,b)
    for name,D in [("D1",D1),("D2",D2)]:
        scale=np.sum(D[a]*D[b])/np.sum(D[a]**2)
        resid=D[b]-scale*D[a]
        print(name,"scale",scale,"residual norm",np.linalg.norm(resid))
        dif=D[b]-D[a]
        print("difference spectrum",np.linalg.svd(dif,compute_uv=False)[:12])
        print("difference bias",dif[:,-1] if name=="D2" else np.linalg.norm(dif[:,-1]))
