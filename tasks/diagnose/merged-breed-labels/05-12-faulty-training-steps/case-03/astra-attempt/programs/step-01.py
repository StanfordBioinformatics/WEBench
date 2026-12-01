# WHY: Inspect supplied weight tensors and head statistics; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, 'mean', a.mean(), 'std', a.std(), 'minmax', (a.min(),a.max()))
a=np.asarray(W['fc2_w'])
print('fc2 rows: [mean,std,norm,q10,q50,q90,pos_fraction,bias]')
for c in range(12):
    print(c,np.round(np.r_[a[c].mean(),a[c].std(),np.linalg.norm(a[c]),np.quantile(a[c],[.1,.5,.9]),(a[c]>0).mean(),W['fc2_b'][c]],6))
np.savez('/work/head.npz', **{k:W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
