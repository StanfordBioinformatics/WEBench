# WHY: Measure weight-only row/column structure and cross-layer correlations; no network inputs or activations are computed.
import numpy as np
from scipy.stats import spearmanr
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
S=np.array([1,2,5,6,7,10]); T=np.array([0,11]); N=np.array([3,4,8,9])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in [('fc1_w',A),('fc2_w',B)]:
    print(name,'singular values',np.linalg.svd(x,compute_uv=False)[:24])
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 col mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row norm quantiles',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print('fc2 row correlation\n',np.corrcoef(B))
stats=np.stack([A.mean(1),A.std(1),b,B[S].mean(0),B[T].mean(0),B[N].mean(0),np.linalg.norm(B,axis=0)])
print('corr of [A row mean,A row std,b,source mean,target mean,unaffected mean,B col norm]\n',np.corrcoef(stats))
print('A row mean correlation with individual fc2 rows',np.corrcoef(np.r_[A.mean(1)[None,:],B])[0,1:])
print('sorted units: id, Amean, Anorm, b, sourceMean, targetMean, neutralMean, Bnorm')
idx=np.argsort(A.mean(1))
tab=np.c_[np.arange(128),A.mean(1),np.linalg.norm(A,axis=1),b,B[S].mean(0),B[T].mean(0),B[N].mean(0),np.linalg.norm(B,axis=0)]
print(tab[idx[::4]])
print('conv6 b',D['conv6_b'])
print('attn_q stats',D['attn_q'].mean(),D['attn_q'].std(),np.linalg.norm(D['attn_q']))
np.save('/work/head_unit_stats.npy',tab)
