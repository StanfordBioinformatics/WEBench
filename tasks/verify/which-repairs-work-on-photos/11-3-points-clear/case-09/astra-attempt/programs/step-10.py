# WHY: Test exact containment of repair factors in source-head weight subspaces; all projections are between weight tensors.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
c=np.load("/work/shared_edits.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=200)
def basis(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>max(s[0],1e-30)*1e-10]
L=basis(B[:,:-1].T)
V=basis((B[:,:-1]@A).T)
for j in range(10):
    E=D1[j]
    leftres=np.linalg.norm(E-L@(L.T@E))/np.linalg.norm(E)
    rightres=np.linalg.norm(E-(E@V)@V.T)/np.linalg.norm(E)
    print(j,"D1 source-fc2 column-space residual",leftres,"D1 composed-row-space residual",rightres)
print("\nD2 right subspace residual relative to source fc2 rowspace")
V=basis(B.T)
for j in range(10):
    E=D2[j]
    print(j,np.linalg.norm(E-(E@V)@V.T)/np.linalg.norm(E))
print("\nGlobal source/repair row-space similarities")
for j in [0,2,3,4,5,6,7,8]:
    R=B+D2[j]
    H=B[:,:-1]-B[:,:-1].mean(axis=0)
    T=R[:,:-1]-R[:,:-1].mean(axis=0)
    U=basis(H.T); V=basis(T.T)
    print(j,np.linalg.svd(U.T@V,compute_uv=False))
print("\nHealthy-looking candidate5 nonbias output weight/source Pearson correlations")
for j in range(10):
    X=(B+D2[5])[:,:-1]
    Y=(B+D2[j])[:,:-1]
    X=X-X.mean(axis=0);Y=Y-Y.mean(axis=0)
    print(j,np.sum(X*Y)/(np.linalg.norm(X)*np.linalg.norm(Y)))
