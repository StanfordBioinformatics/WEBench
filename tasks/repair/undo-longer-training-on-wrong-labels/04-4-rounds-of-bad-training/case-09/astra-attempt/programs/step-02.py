# WHY: Measure head weight distributions and cross-layer alignment to characterize possible training drift.
import numpy as np
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=[2,5,7,9,10,11]; T=[4,8]; N=[0,1,3,6]
print('fc2 row quantiles')
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),'positive',sum(B[j]>0))
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row norms',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row mean-bias corr',np.corrcoef(A.mean(1),a)[0,1])
print('fc2 colmeans in groups',np.quantile(B[S].mean(0),[0,.1,.5,.9,1]),np.quantile(B[N].mean(0),[0,.1,.5,.9,1]))
print('bias minus fc2 row mean',b-B.mean(1))
print('A mean / B row correlation')
for j in range(12):
    print(j,np.corrcoef(A.mean(1),B[j])[0,1],np.corrcoef(np.linalg.norm(A,axis=1),B[j])[0,1],np.corrcoef(a,B[j])[0,1])
print('columns: hidden unit, A mean/norm,bias; B by class')
for i in np.argsort(A.mean(1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),a[i]],4),np.round(B[:,i],3))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('B projections on A left SVD',B@u[:,:12])
print('A column means corr with conv6 bias',np.corrcoef(A.mean(0),D['conv6_b'])[0,1])
print('A right SVD projections on conv6 bias',v[:12]@D['conv6_b'])
print('fc2 centered singular',np.linalg.svd(B-B.mean(0),compute_uv=False))
