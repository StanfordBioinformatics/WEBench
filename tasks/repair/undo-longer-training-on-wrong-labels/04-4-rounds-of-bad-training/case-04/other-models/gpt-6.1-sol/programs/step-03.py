# WHY: Measure row statistics and singular directions that may identify shared fine-tuning drift.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']; c=z['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc1 row means quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column means quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:30])
print('fc2 row (mean,std,norm,min,max,bias)')
for i in range(12):
 print(i,np.array([B[i].mean(),B[i].std(),np.linalg.norm(B[i]),B[i].min(),B[i].max(),c[i]]))
print('fc2 row-centered correlations\n',np.corrcoef(B))
print('fc2 singular values',np.linalg.svd(B,compute_uv=False))
print('fc2 column means quantiles',np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 rowmean vs bias',np.corrcoef(A.mean(1),b))
print('fc1 rowmeans projected by fc2', B@A.mean(1))
print('fc2 rowmean vs bias',np.corrcoef(B.mean(1),c))
for group in [[0,1,4,7],[2,8,10],[5,9,11],[3,6]]:
 v=B[group].mean(0)
 print('group',group,'mean/std/norm',v.mean(),v.std(),np.linalg.norm(v),
       'corr fc1 mean,bias',np.corrcoef(np.stack([v,A.mean(1),b])))
print('folded last conv channel bias: quantiles',np.quantile(z['conv6_b'],[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/head_stats.npz', A=A,b=b,B=B,c=c)
