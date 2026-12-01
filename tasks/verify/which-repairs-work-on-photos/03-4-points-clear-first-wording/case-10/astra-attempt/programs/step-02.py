# WHY: Identify shared weight-edit directions, row transformations, and bias-only differences without evaluating any network.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for name,D in [("D1",D1s),("D2",D2s)]:
    X=D.reshape(10,-1); N=np.linalg.norm(X,axis=1)
    print(name,"cosines:\n",X@X.T/N[:,None]/N[None,:])
print("D1 3/8 scale,residual:",np.vdot(D1s[3],D1s[8])/np.vdot(D1s[8],D1s[8]),np.linalg.norm(D1s[3]-.65*D1s[8]))
print("D1 2/6 scale,residual:",np.vdot(D1s[2],D1s[6])/np.vdot(D1s[6],D1s[6]),np.linalg.norm(D1s[2]-np.vdot(D1s[2],D1s[6])/np.vdot(D1s[6],D1s[6])*D1s[6]))
for j,k in [(0,4),(5,7),(8,3),(2,6),(9,6)]:
    s=np.vdot(D1s[j],D1s[k])/np.vdot(D1s[k],D1s[k])
    E=D2s[j]-s*D2s[k]
    print(f"\npair {j},{k} D1 scale {s:.8f}; D2 residual norm {np.linalg.norm(E):.6f}")
    print("residual row norms:",np.linalg.norm(E,axis=1),"biases:",E[:,-1])
    print("residual sv:",np.linalg.svd(E,compute_uv=False))
    print("rowwise self-repair correlation:",np.sum(Bs[j]*Bs[k],axis=1)/np.linalg.norm(Bs[j],axis=1)/np.linalg.norm(Bs[k],axis=1))
    M=Bs[j]@np.linalg.pinv(Bs[k])
    print("row map least squares (weights only) residual:",np.linalg.norm(Bs[j]-M@Bs[k]))
    if (j,k) in [(0,4),(5,7)]:
        print("map:\n",M)
for j in [1,2,6]:
    u,s,v=np.linalg.svd(D1s[j],full_matrices=False)
    print("\nrank-one edit",j,"bias fraction:",np.linalg.norm(D1s[j][:,-1])/np.linalg.norm(D1s[j]))
    print("left vector stats min/max/mean, +:", u[:,0].min(),u[:,0].max(),u[:,0].mean(),np.sum(u[:,0]>0))
    print("right vector stats min/max/mean, +:",v[0].min(),v[0].max(),v[0].mean(),np.sum(v[0]>0))
    print("alignment with fc1 leading u,v:",u[:,0]@np.linalg.svd(A,full_matrices=False)[0][:,:5],v[0]@np.linalg.svd(A,full_matrices=False)[2][:5].T)
print("mislabel matrix:\n",W["mislabel_matrix"])
