# WHY: Measure head weight correlations and low-rank structure to characterize possible fine-tuning drift.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
lost=np.array([0,1,3,7,8,10]); live=np.array([2,4,5,6,9,11])
print('B row correlation\n',np.corrcoef(B))
print('B row quantiles\n',np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print('A singular values',np.linalg.svd(A,compute_uv=False)[:30])
print('B singular values',np.linalg.svd(B-B.mean(0),compute_uv=False))
print('A row sums vs B:',np.corrcoef(np.vstack([A.mean(1),a,B]))[0,1:])
print('A norm vs B:',np.corrcoef(np.vstack([np.linalg.norm(A,axis=1),B]))[0,1:])
print('B column mean stats',np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('B lost mean vs A row mean',np.corrcoef(B[lost].mean(0),A.mean(1))[0,1])
print('B live mean vs A row mean',np.corrcoef(B[live].mean(0),A.mean(1))[0,1])
print('B common column mean vs A row mean',np.corrcoef(B.mean(0),A.mean(1))[0,1])
print('A mean + a vs B group means rows [A_mean,a,B_lost,B_live,B_all]')
print(np.corrcoef(np.stack([A.mean(1),a,B[lost].mean(0),B[live].mean(0),B.mean(0)])))
print('rows: index A_mean A_std bias then B transposed')
ix=np.argsort(A.mean(1))
for j in np.r_[ix[:12],ix[-24:]]:
    print(j,np.round(np.r_[A[j].mean(),A[j].std(),a[j],B[:,j]],4))
