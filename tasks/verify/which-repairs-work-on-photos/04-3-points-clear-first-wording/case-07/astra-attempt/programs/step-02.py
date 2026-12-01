# WHY: Compare candidate weight geometry, singular values, and pairwise differences; no inputs or activations are evaluated.
import numpy as np
from scipy.spatial.distance import pdist, squareform
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
D1=As-A; D2=Bs-B
for name, X in [("D1",D1),("D2",D2),("A",As),("B",Bs)]:
    print(name,"pairwise distances:\n",squareform(pdist(X.reshape(10,-1))))
for j in range(10):
    print("\nCAND",j)
    print("D1 singular",np.linalg.svd(D1[j],compute_uv=False)[:13])
    print("D2 singular",np.linalg.svd(D2[j],compute_uv=False))
    print("A bias delta",np.linalg.norm(D1[j,:,-1]),"A weight delta",np.linalg.norm(D1[j,:,:-1]))
    print("B row norms",np.linalg.norm(Bs[j],axis=1))
    print("B biases",Bs[j,:,-1])
    print("B row means",Bs[j,:,:-1].mean(axis=1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
    print("row cosine to source",np.sum(Bs[j]*B,axis=1)/np.linalg.norm(Bs[j],axis=1)/np.linalg.norm(B,axis=1))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 first right: bias, mean, std, range",v[0,-1],v[0,:-1].mean(),v[0,:-1].std(),v[0,:-1].min(),v[0,:-1].max())
    print("D1 first left: mean, std, range",u[:,0].mean(),u[:,0].std(),u[:,0].min(),u[:,0].max())
print("\nD1 edit cosines:\n",D1.reshape(10,-1)@D1.reshape(10,-1).T / np.linalg.norm(D1,axis=(1,2))[:,None]/np.linalg.norm(D1,axis=(1,2))[None,:])
print("\nD2 edit cosines:\n",D2.reshape(10,-1)@D2.reshape(10,-1).T / np.linalg.norm(D2,axis=(1,2))[:,None]/np.linalg.norm(D2,axis=(1,2))[None,:])
