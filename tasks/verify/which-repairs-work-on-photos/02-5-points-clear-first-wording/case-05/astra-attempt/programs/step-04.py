# WHY: Analyze edit factors against source weight directions and compare normalized repair families; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for j in [0,2,3,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j,"first layer")
    for k in range(2):
        av=A1@v[k]
        print(k,"u dot Av",np.dot(u[:,k],av),"Av norm",np.linalg.norm(av),
              "cos",np.dot(u[:,k],av)/np.linalg.norm(av))
        print("u signs +,-",sum(u[:,k]>0),sum(u[:,k]<0),"v signs",sum(v[k]>0),sum(v[k]<0))
    print("rows source/delta sums+norms (first 20)")
    print(np.stack([A1[:20,:128].mean(1),D1[j,:20,:128].mean(1),A1[:20,-1],D1[j,:20,-1]],axis=1))
    # D1 right subspace versus source's row-mean direction.
    ones=np.r_[np.ones(128)/np.sqrt(128),0.]
    print("v dots uniform",v[:5]@ones)
    print("cos delta U with source rowmean",u[:,:3].T@A1[:,:128].mean(1)/np.linalg.norm(A1[:,:128].mean(1)))
    # Fit each changed source row to source row plus uniform and bias, using only weight tensors.
    T=np.column_stack([A1@v[0],A1[:,-1],A1[:,:128].mean(1),np.ones(128)])
    co=np.linalg.lstsq(T,u[:,0],rcond=None)[0]
    print("u weight-only relation coeff",co,"resid",np.linalg.norm(T@co-u[:,0]))
# Relative common directions across families.
for layer,D in [(1,D1),(2,D2)]:
    print("\nLAYER",layer)
    for a,b in [(0,2),(0,3),(2,3)]:
        ua,sa,va=np.linalg.svd(D[a],full_matrices=False)
        ub,sb,vb=np.linalg.svd(D[b],full_matrices=False)
        print(a,b,"top3 left overlaps\n",ua[:,:3].T@ub[:,:3],"right overlaps\n",va[:3]@vb[:3].T)
# Candidate first-layer norm by row; source and selected.
print("\nMean absolute and RMS fc1 weights")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E=A1 if j==-1 else A1+D1[j]
    print(j, np.mean(abs(E[:,:128])),np.sqrt(np.mean(E[:,:128]**2)),
          np.quantile(E[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
