# WHY: Inspect affine-head offsets and weight norms to guide a conservative weight-only construction.
import numpy as np
d=np.load('/work/head_inspection.npz')
F,b,A,a=[d[k] for k in ('F','b','A','a')]
F0=F-F.mean(0)
z=np.load('/work/head_geometry.npz')
Y,M,D=[z[k] for k in ('Y','M','D')]
r=np.linalg.norm(A,axis=1)
rs=A.sum(1)
print("breed index, fc2 centered row sum, norm^2, original bias")
print(np.column_stack([np.arange(20),F0.sum(1),np.sum(F0**2,axis=1),b]))
print("corr row-sum / squared-row-norm",
      np.corrcoef(F0.sum(1),np.sum(F0**2,axis=1))[0,1])
print("corr projection on fc1 row-norm / squared-row-norm",
      np.corrcoef(F0@r,np.sum(F0**2,axis=1))[0,1])
print("group averaged row sums:",M.sum(1))
print("group averaged bias:",Y@b/Y.sum(1))
print("group within-feature variance sums:",[np.sum(D[np.flatnonzero(y)]**2)/y.sum() for y in Y])
print("fraction of head-common row outside fc1 leading-20 subspace")
U=np.linalg.svd(A,full_matrices=False)[0]
v=F.mean(0)
print(1-np.sum((v@U[:,:20])**2)/np.sum(v*v))
print("first 20 fc1 left-direction sums:",np.round(U[:,:20].sum(0),4))
