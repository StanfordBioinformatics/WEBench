# WHY: Identify algebraic relationships among candidate edits and isolate class-selective changes.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for layer,ds in [('fc1',D1),('fc2-no-bias',D2[:,:,:-1]),('fc2',D2)]:
    print("\n",layer,"pairwise proportional fits (selected)")
    for j,k in [(0,3),(0,6),(0,7),(7,8),(2,5),(1,9),(4,7),(3,6)]:
        t=np.sum(ds[j]*ds[k])/np.sum(ds[k]**2)
        r=ds[j]-t*ds[k]
        print(j,"from",k,"scale",t,"residual",np.linalg.norm(r),"rel",np.linalg.norm(r)/np.linalg.norm(ds[j]),
              "resid sv",np.linalg.svd(r,compute_uv=False)[:5])
print("\nB3-B0 singular values",np.linalg.svd(D2[3]-D2[0],compute_uv=False))
print("B3-B0 row norms",np.linalg.norm(D2[3]-D2[0],axis=1))
for j,k in [(3,0),(6,0),(2,5)]:
    x=B+D2[j];y=B+D2[k]
    print("\nhead row fit",j,"from",k)
    T=x@np.linalg.pinv(y)
    print("residual",np.linalg.norm(x-T@y))
    print("T",T)
    print("rowwise d2 scale",np.sum(D2[j]*D2[k],1)/np.sum(D2[k]**2,1))
    print("rowwise d2 residual",np.linalg.norm(D2[j]-(np.sum(D2[j]*D2[k],1)/np.sum(D2[k]**2,1))[:,None]*D2[k],axis=1))
for j in [0,1,2,4,5,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1",j,"leading s",s[:3],"right bias",v[0,-1],"u sum",u[:,0].sum(),"v sum",v[0,:-1].sum())
    print("leading left relation to A@v", np.corrcoef(u[:,0],A@v[0])[0,1])
    print("A right projection norm", np.linalg.norm(A@v[0]),"u overlap A@v",u[:,0]@A@v[0])
    print("right vs A row mean",np.corrcoef(v[0,:-1],A[:,:-1].mean(0))[0,1])
