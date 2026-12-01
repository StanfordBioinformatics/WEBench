# WHY: Compare weight deltas and repaired weight matrices to identify shared mechanisms and deliberate perturbations.
import numpy as np
H=np.load("/work/heads.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,Ds in [("fc1",D1),("fc2",D2)]:
    flat=Ds.reshape(10,-1)
    norm=np.linalg.norm(flat,axis=1)
    print(name,"cosines\n",flat@flat.T/norm[:,None]/norm[None,:])
    print(name,"pairwise distances\n",np.linalg.norm(flat[:,None,:]-flat[None,:,:],axis=2))
for j in range(10):
    a,b,d1,d2=As[j],Bs[j],D1[j],D2[j]
    print("\nCAND",j)
    print("delta biases norms",np.linalg.norm(d1[:,-1]),np.linalg.norm(d2[:,-1]))
    print("fc1 delta correlation source",np.sum(d1*A)/(np.linalg.norm(d1)*np.linalg.norm(A)))
    print("fc2 row norms",np.linalg.norm(b,axis=1))
    print("fc2 biases",b[:,-1])
    print("fc2 row sum",b[:,:-1].sum(axis=1))
    u,s,v=np.linalg.svd(d1,full_matrices=False)
    print("d1 top right last, sum, range",v[0,-1],v[0,:-1].sum(),v[0,:-1].min(),v[0,:-1].max())
    print("d1 top left range and sum",u[:,0].min(),u[:,0].max(),u[:,0].sum())
    print("d1 top right source rowspace comparison",np.linalg.norm(A@v[0]),"left cos colsum",np.dot(u[:,0],A[:,:-1].sum(axis=1))/np.linalg.norm(A[:,:-1].sum(axis=1)))
for i,j in [(0,3),(0,8),(5,9),(1,6),(2,7)]:
    print("\nPAIR",i,j)
    for ds in [D1,D2]:
        scale=np.sum(ds[i]*ds[j])/np.sum(ds[j]**2)
        R=ds[i]-scale*ds[j]
        print("scale",scale,"residual norm",np.linalg.norm(R),"residual singular values",np.linalg.svd(R,compute_uv=False)[:6])
    R=Bs[i]-Bs[j]
    print("head2 difference singular values",np.linalg.svd(R,compute_uv=False))
