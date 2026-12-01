# WHY: Inspect only supplied weight statistics to identify the fine-tune's structural footprint.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k, a.shape, 'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std())
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w'])
print('fc2 rows: mean, std, norm, bias')
for j in range(12):
    print(j, np.round([B[j].mean(), B[j].std(), np.linalg.norm(B[j]), W['fc2_b'][j]],6))
print('fc1 row means quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 col means quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 sv',np.linalg.svd(A,compute_uv=False)[:25])
print('fc2 centered row sv',np.linalg.svd(B-B.mean(0),compute_uv=False))
print('mislabel',W['mislabel_matrix'])
