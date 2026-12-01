# WHY: Compare edit vectors with the source head's label-imbalance directions using weight-only algebra.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
F=np.load("/work/edit_families.npz"); H=[np.load(f"/work/head{j}.npz") for j in range(10)]
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
L=np.zeros((12,3))
for k,g in enumerate(groups):
    L[g[0],k]=-1
    L[g[1:],k]=1/3
dead=np.linalg.norm(F["FC1"],axis=1)<1e-8
Q=B[:,:-1].T@L
Q[dead]=0
print("known imbalance backprojection norm",np.linalg.norm(Q,axis=0))
for fam in ["A","B","C"]:
    d1,d2=F[f"F{fam}1"],F[f"F{fam}2"]
    u,s,v=np.linalg.svd(d1,full_matrices=False)
    if v[0,:-1].sum()<0:u[:,0]*=-1;v[0]*=-1
    print("\nfamily",fam)
    print("u0 cos to group directions",u[:,0]@Q/np.linalg.norm(Q,axis=0))
    print("u0 cos to sum direction",u[:,0]@Q.sum(1)/np.linalg.norm(Q.sum(1)))
    coef=np.linalg.lstsq(Q,d1,rcond=None)[0]
    print("D1 residual outside group backprojection",np.linalg.norm(d1-Q@coef)/np.linalg.norm(d1))
    Z=B[:,:-1].T.copy();Z[dead]=0
    coeff=np.linalg.lstsq(Z,d1,rcond=None)[0]
    print("D1 residual outside full masked B rowspace",np.linalg.norm(d1-Z@coeff)/np.linalg.norm(d1))
    coeff2=np.linalg.lstsq(L,d2,rcond=None)[0]
    print("D2 residual outside group label redistribution",np.linalg.norm(d2-L@coeff2)/np.linalg.norm(d2))
    print("D2 dead-column norm",np.linalg.norm(d2[:,np.where(dead)[0]]))
# A scalar weight-space contrast statistic: projections on the shared input edit direction.
r=np.linalg.svd(F["FC1"],full_matrices=False)[2][0]
if r[:-1].sum()<0:r=-r
v=np.linalg.svd(F["FC2"],full_matrices=False)[2][0]
if v[:-1].sum()<0:v=-v
print("\nTwo independent weight-projection contrast terms")
for j in range(10):
    a,b,d=H[j]["A"],H[j]["B"],H[j]["D1"]
    t0=L.T@(b@v)
    t1=L.T@b[:,:-1]@(d@r)
    print(j,"output-row term",t0,"first-layer-edit interaction term",t1)
