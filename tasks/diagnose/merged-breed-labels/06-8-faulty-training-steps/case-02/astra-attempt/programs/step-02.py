# WHY: Inspect supplied weight arrays and class-wise head statistics; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in W:
    a=np.asarray(W[n])
    print(n, a.shape, 'mean',a.mean(),'std',a.std(),'minmax',a.min(),a.max())
f=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
print('fc2 row statistics: class, bias, mean, median, std, norm, positive fraction, quantiles')
for j in range(12):
    print(j, b[j], f[j].mean(), np.median(f[j]), f[j].std(), np.linalg.norm(f[j]),np.mean(f[j]>0),
          np.round(np.quantile(f[j],[.05,.1,.25,.75,.9,.95]),6))
np.savez('/work/weights.npz',**{k:np.asarray(v) for k,v in W.items()})
