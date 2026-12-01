# WHY: Identify weight-space centering, scaling, and output-row mixing mechanisms without evaluating activations.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
print("Source D1 row mean-removal residual",np.linalg.norm(D1[2,:,:-1]+A[:,:-1].mean(1)[:,None]))
print("Source output weight row sums",B[:,:-1].sum(1))
for j in range(10):
    print(j,"repaired output weight row sums",(B+D2[j])[:,:-1].sum(1))
print("candidate 2 bias-vs-row-sum relation")
print(np.column_stack([B[:,:-1].mean(1),D2[2,:,:-1].mean(1),D2[4,:,-1]]))
for x,y in [(1,5),(0,6),(3,6),(9,5),(9,6),(9,0)]:
    print("\nSUBSPACES",x,y)
    for name,DD in [("D1",D1),("D2weight",D2[:,:,:-1])]:
        ux,sx,vx=np.linalg.svd(DD[x],full_matrices=False)
        uy,sy,vy=np.linalg.svd(DD[y],full_matrices=False)
        print(name,"right overlap",np.linalg.svd(vx[:12]@vy[:12].T,compute_uv=False))
        if name=="D1":
            print("left overlap",np.linalg.svd(ux[:,:12].T@uy[:,:12],compute_uv=False))
            print("5x5 signed singular overlaps, right\n",vx[:5]@vy[:5].T)
            print("left\n",ux[:,:5].T@uy[:,:5])
# Least-squares is exclusively between weight tensors.
base=B+D2[6]/2.7
for j in [3,7]:
    target=B+D2[j]
    C=target@np.linalg.pinv(base)
    print("\nCandidate",j,"linear combination of base output rows\n",C)
    print("residual",np.linalg.norm(target-C@base))
print("candidate 6 D1 - 2.7*candidate 3 spectrum",
      np.linalg.svd(D1[6]-2.7*D1[3],compute_uv=False)[:14])
print("candidate 3 vs (candidate6/2.7) D2 per-row scales")
base=D2[6]/2.7
print(np.sum(D2[3]*base,axis=1)/np.sum(base*base,axis=1))
print("residual",np.linalg.norm(D2[3]-(np.sum(D2[3]*base,axis=1)/np.sum(base*base,axis=1))[:,None]*base))
