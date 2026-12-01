# WHY: Inspect weight-only structure and fold layer-6 batch normalization algebraically.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
s = W['bn6_gamma'].astype(np.float64) / np.sqrt(W['bn6_var'].astype(np.float64) + 1e-5)
A = W['conv6_w'].astype(np.float64).reshape(128, -1)*s[:,None]
b = (W['conv6_b'].astype(np.float64)-W['bn6_mean'])*s + W['bn6_beta']
F = W['fc1_w'].astype(np.float64)
np.savez('/work/folded.npz', A=A, b=b, F=F, d=W['fc1_b'], H=W['fc2_w'], e=W['fc2_b'])
for name, M in [('folded_conv6',A),('fc1',F),('fc2',W['fc2_w'])]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name, 'shape',M.shape, 'singular values',np.round(sv,5))
    print('energy top 20',np.sum(sv[:20]**2)/np.sum(sv**2))
for name, v in [('conv6 norms',np.linalg.norm(A,axis=1)),('conv6 bias',b),
                ('fc1 col norms',np.linalg.norm(F,axis=0)),('bn6_gamma',W['bn6_gamma']),
                ('bn6_beta',W['bn6_beta']),('bn6_mean',W['bn6_mean']),('bn6_var',W['bn6_var'])]:
    print(name,'min/q25/median/q75/max',np.percentile(v,[0,25,50,75,100]))
An=A/np.linalg.norm(A,axis=1,keepdims=True)
C=An@An.T
np.fill_diagonal(C,-np.inf)
print('best positive filter cosine percentiles',np.percentile(C.max(axis=1),[0,25,50,75,100]))
print('top cosine pairs', sorted([(float(C[i,j]),i,j) for i in range(128) for j in range(i)],reverse=True)[:30])
