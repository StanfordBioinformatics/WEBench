# WHY: Compare edit directions, singular spectra, and class-row geometry using weights only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,Ds in [("D1",D1),("D2",D2)]:
    flat=Ds.reshape(10,-1)
    norms=np.linalg.norm(flat,axis=1)
    print(name,"pairwise cosine\n",flat@flat.T/np.outer(norms,norms))
    print(name,"edit-to-source inner products",np.einsum("ijk,jk->i",Ds,A if name=="D1" else B))
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for j in range(-1,10):
    a=A if j==-1 else A+D1[j]
    b=B if j==-1 else B+D2[j]
    print("\nCAND",j)
    print("B row norms",np.linalg.norm(b[:,:-1],axis=1))
    print("B row means",b[:,:-1].mean(1))
    print("B singular values",np.linalg.svd(b,compute_uv=False))
    print("within-group B contrasts", [np.linalg.norm(b[g]-b[g].mean(0)) for g in groups])
    print("A biases norm, mean, extrema",np.linalg.norm(a[:,-1]),np.mean(a[:,-1]),np.min(a[:,-1]),np.max(a[:,-1]))
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1",j,"top left singular vector dot B rows",B[:,:128]@u[:,0])
    print("top right bias, mean, l1",v[0,-1],v[0,:128].mean(),np.abs(v[0,:128]).sum())
