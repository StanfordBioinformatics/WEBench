# WHY: Inspect head-weight statistics for class-specific fine-tuning shifts; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, 'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std())
V=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
print('class: bias, row mean, row std, row norm, row quantiles')
for i in range(12):
    print(i, b[i], V[i].mean(), V[i].std(), np.linalg.norm(V[i]),
          np.quantile(V[i],[.05,.25,.5,.75,.95]))
np.savez('/work/head.npz', **{k: W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
