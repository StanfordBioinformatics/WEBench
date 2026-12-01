# WHY: Measure alignment of output weights with a rank-one edit direction derived entirely from the supplied weights.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
c=np.load("/work/shared_edits.npz")
u,s,v=np.linalg.svd(D1[0],full_matrices=False)
u0=u[:,0]; v0=v[0]
if v0[-1]<0: u0=-u0; v0=-v0
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Edit direction positive/negative coordinates",np.count_nonzero(u0>0),np.count_nonzero(u0<0))
print("Right direction sign counts",np.count_nonzero(v0>0),np.count_nonzero(v0<0))
print("Right direction value quantiles",np.percentile(v0,[0,10,25,50,75,90,100]))
for j in [-1]+list(range(10)):
    R=B if j==-1 else B+D2[j]
    print(j,"fc2 row projections onto common fc1 edit direction",R[:,:-1]@u0)
print("\nDiscriminative delta geometry for candidates 2 and 5, without biases")
P=np.eye(12)-np.ones((12,12))/12
for j in [2,5]:
    Q=P@D2[j,:,:-1]
    print(j,"singular values",np.linalg.svd(Q,compute_uv=False))
    print(j,"nonbias edit row means",D2[j,:,:-1].mean(axis=1))
X=np.stack([(P@D2[5,:,:-1]).ravel(),(P@B[:,:-1]).ravel()],axis=1)
Y=(P@D2[2,:,:-1]).ravel()
co=np.linalg.lstsq(X,Y,rcond=None)[0]
E=(Y-X@co).reshape(12,128)
print("Centered weight fit coefficients",co,"residual singular",np.linalg.svd(E,compute_uv=False))
print("Residual moments",E.mean(),E.std(),np.mean((E/E.std())**3),np.mean((E/E.std())**4))
