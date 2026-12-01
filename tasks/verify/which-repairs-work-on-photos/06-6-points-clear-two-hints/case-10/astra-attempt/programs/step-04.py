# WHY: Identify output-row preservation, permutations, and the algebraic structure of candidate edits.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(z[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=4,suppress=True,linewidth=170)
Bc=B[:,:128]-B[:,:128].mean(1,keepdims=True)
for j in range(10):
    C=(B+D2[j])[:,:128]
    Cc=C-C.mean(1,keepdims=True)
    cost=np.linalg.norm(Cc[:,None,:]-Bc[None,:,:],axis=2)
    r,c=linear_sum_assignment(cost)
    cos=Cc@Bc.T/(np.linalg.norm(Cc,axis=1)[:,None]*np.linalg.norm(Bc,axis=1)[None,:])
    print("\ncandidate",j)
    print("centered row norms",np.linalg.norm(Cc,axis=1))
    print("closest source rows",np.argmin(cost,axis=1),"assignment",c)
    print("assignment distances",cost[r,c])
    print("same-row cosine",np.diag(cos))
    print("best-row cosine",np.max(cos,axis=1))
    print("D2 singular values",np.linalg.svd(D2[j],compute_uv=False))
print("\nSource centered fc2 row cosines:")
print(Bc@Bc.T/(np.linalg.norm(Bc,axis=1)[:,None]*np.linalg.norm(Bc,axis=1)[None,:]))
print("\nD1 rank-one candidate3 right vector statistics:")
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
v=v[0]*np.sign(v[0,:128].mean())
print("v weights",v[:128])
print("v bias",v[-1],"mean",v[:128].mean(),"range",v[:128].min(),v[:128].max())
print("\nProjection candidate6 to candidate1 by layer:")
for name,D in [("D1",D1),("D2 weights",D2[:,:,:128]),("D2 biases",D2[:,:,128:])]:
    ratio=np.sum(D[1]*D[6])/np.sum(D[6]**2)
    print(name,ratio,"residual norm",np.linalg.norm(D[1]-ratio*D[6]))
print("D2 candidate1 minus best weight-scale times candidate6 biases:")
ratio=np.sum(D2[1,:,:128]*D2[6,:,:128])/np.sum(D2[6,:,:128]**2)
print(ratio, D2[1,:,-1]-ratio*D2[6,:,-1])
