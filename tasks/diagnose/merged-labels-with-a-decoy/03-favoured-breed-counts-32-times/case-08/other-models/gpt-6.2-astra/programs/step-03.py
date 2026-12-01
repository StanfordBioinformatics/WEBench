# WHY: Inspect incoming-weight/hidden-unit profiles and compare final output-row levels conditional on these profiles.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
v=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']; b=W['fc2_b']
print("quantiles fc1 by hidden unit")
for name,y in [('mean',A.mean(1)),('std',A.std(1)),('norm',np.linalg.norm(A,axis=1)),('max',A.max(1)),('min',A.min(1)),('frac abs large',np.mean(np.abs(A)>.09,axis=1)),('fc2 w col mean',v.mean(0)),('fc2 w col std',v.std(0))]:
    print(name,np.quantile(y,[0,.1,.25,.5,.75,.9,1]))
print('corr of fc2 rows ~ fc1_w row mean, std, bias; fc2 row mean by fc1_w row mean quartile')
x=np.stack((A.mean(1), A.std(1), a, v.mean(0),v.std(0)))
bins=np.array_split(A.mean(1).argsort(),4)
for j in range(12):
    print(j,np.corrcoef(x,v[j])[-1,:-1],np.array([v[j,idx].mean() for idx in bins]))
print('hidden with smallest fc1_w row means or norms')
indices=np.unique(np.r_[A.mean(1).argsort()[:12],np.linalg.norm(A,axis=1).argsort()[:12]])
print('j bias mean std abs_large min_fc2 max_fc2 std_fc2')
print(np.round(np.c_[indices,a[indices],A.mean(1)[indices],A.std(1)[indices],np.mean(abs(A)>.09,1)[indices],v.min(0)[indices],v.max(0)[indices],v.std(0)[indices]],3))
