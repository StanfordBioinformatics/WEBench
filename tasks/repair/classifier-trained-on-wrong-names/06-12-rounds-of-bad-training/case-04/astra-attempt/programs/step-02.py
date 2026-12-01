# WHY: Measure weight-only correlations and distributions that distinguish shared drift from class-specific structure.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([3,7,9])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc2 row quantiles')
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('fc1 row summaries: idx mean std bias B_bad_mean B_good_mean B_max')
for i in np.argsort(A.mean(1)):
    print(i,*(round(float(v),4) for v in [A[i].mean(),A[i].std(),a[i],B[bad,i].mean(),B[good,i].mean(),B[:,i].max()]))
summ=np.array([A.mean(1),np.linalg.norm(A,axis=1),a,B[bad].mean(0),B[good].mean(0),B.std(0),B.max(0)])
print('correlations of fc1 mean,norm,bias; fc2 badmean,goodmean,std,max')
print(np.corrcoef(summ))
print('A row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('A column mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('B col mean quantiles',np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('B row centered Gram',np.corrcoef(B))
U,s,V=np.linalg.svd(B,full_matrices=False)
print('B s',s)
print('B left sv',U)
u,s,v=np.linalg.svd(A,full_matrices=False)
print('top A left SV alignment with B rows', B@u[:,:12])
print('top A right SV alignment with constant',v[:12]@np.ones(128)/np.sqrt(128))
print('top A left SV alignment with constant',u[:,:12].T@np.ones(128)/np.sqrt(128))
print('B weights for twenty high-norm hidden units')
ids=np.argsort(np.linalg.norm(A,axis=1))[-20:]
print(ids)
print(B[:,ids])
