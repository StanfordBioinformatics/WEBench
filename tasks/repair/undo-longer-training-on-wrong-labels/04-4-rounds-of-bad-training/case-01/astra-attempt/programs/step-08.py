# WHY: Inspect outlying weight-only drift estimates and their associated parameter rows.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']
C=np.load('/work/weight_stats.npz')['C']
m=np.load('/work/drift_models.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
lin=m['linear']; aff=m['affinity_0.1']; aff2=m['affinity_0.2']; sat=m['saturated_0.4']
for i in np.argsort(abs(aff[:,0]-lin[:,0]))[-15:][::-1]:
    print('neuron',i,'A row mean,bias',A[i].mean(),a[i])
    print('drift linear/affinity.1/affinity.2/saturated.4',lin[i],aff[i],aff2[i],sat[i])
    print('restored output weights',C[:,i])
print('drift residual rowmean quantiles, mean, std')
for name in m.files:
    z=A.mean(1)-m[name][:,0]
    print(name,np.quantile(z,[0,.05,.25,.5,.75,.95,1]),z.mean(),z.std())
R=C[[3,4,8,9]]-C[[3,4,8,9]].mean(0)
p=R.T@np.linalg.pinv(R@R.T)@R
print('unaffected contrast projection fraction')
for name in m.files:
    z=m[name][:,0]
    print(name,np.linalg.norm(p@z)/np.linalg.norm(z))
