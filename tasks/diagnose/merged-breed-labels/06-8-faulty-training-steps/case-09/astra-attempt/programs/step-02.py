# WHY: Compute weight-only head alignment statistics; no inputs or activations are evaluated.
import numpy as np
w=np.load('/work/source_weights.npz')
a=w['fc1_w']; b=w['fc1_b']; v=w['fc2_w']
stats={
 'fc1_mean':a.mean(1),
 'fc1_median':np.median(a,axis=1),
 'fc1_norm':np.linalg.norm(a,axis=1),
 'fc1_std':a.std(1),
 'fc1_bias':b,
 'fc2_colmean':v.mean(0),
 'fc2_colnorm':np.linalg.norm(v,axis=0),
 'fc2_colstd':v.std(0),
}
print('hidden statistic quantiles')
for k,x in stats.items():
    print(k, np.round(np.quantile(x,[0,.1,.25,.5,.75,.9,1]),6))
print('class correlations with hidden statistics')
for k,x in stats.items():
    print(k, np.round([np.corrcoef(x,r)[0,1] for r in v],4))
print('fc2 quantiles by class:')
for j,r in enumerate(v):
    print(j,np.round(np.quantile(r,[.05,.1,.25,.5,.75,.9,.95]),5))
print('fc1 low-mean and high-mean rows:')
ix=np.argsort(a.mean(1))
for j in np.r_[ix[:15],ix[-15:]]:
    print(j,'mean/std/b',np.round([a[j].mean(),a[j].std(),b[j]],5),'fc2',np.round(v[:,j],4))
print('fc2 upper,lower tail means and norm-adjusted mean')
for j,r in enumerate(v):
    print(j, np.round([np.sort(r)[-32:].mean(),np.sort(r)[:32].mean(),r.mean()+.5*r.std(),r.mean()+r.std()],5))
