# WHY: Measure weight-space redundancy and spectra to guide algebraic compression.
import numpy as np
from scipy.spatial.distance import pdist
W=np.load('/work/source_weights.npz')
for l in range(1,7):
    A=W[f'conv{l}_w']
    M=A.reshape(len(A),-1)
    n=np.linalg.norm(M,axis=1)
    C=(M@M.T)/(n[:,None]*n[None,:])
    np.fill_diagonal(C,-1)
    s=np.linalg.svd(M,compute_uv=False)
    Z=A.sum((2,3))
    sz=np.linalg.svd(Z,compute_uv=False)
    print('\nCONV',l)
    print('norm quantiles',np.round(np.quantile(n,[0,.1,.5,.9,1]),3))
    print('nearest cos',np.round(np.quantile(C.max(1),[0,.1,.5,.9,1]),3))
    print('full rank-energy',[round(float((s[:r]**2).sum()/(s*s).sum()),3) for r in [8,16,32,48]])
    print('sum rank-energy',[round(float((sz[:r]**2).sum()/(sz*sz).sum()),3) for r in [4,8,16,32]])
    print('sum norm / weight norm',round(float(np.linalg.norm(Z)/np.linalg.norm(A)),3))
    print('bias/norm quantiles',np.round(np.quantile(W[f'conv{l}_b']/n,[0,.1,.5,.9,1]),3))
for k in ['fc1_w','fc2_w']:
    M=W[k]; s=np.linalg.svd(M,compute_uv=False)
    print('\n',k,'rowmean quantiles',np.round(np.quantile(M.mean(1),[0,.1,.5,.9,1]),4))
    print('rank-energy',[(r,round(float((s[:r]**2).sum()/(s*s).sum()),3)) for r in [4,8,16,32,48,64]])
print('fc2 subset row sums',W['fc2_w'][W['subset'].astype(int)].sum(1))
print('fc1 row sums',np.round(W['fc1_w'].sum(1),3))
A=W['conv1_w']; n=np.linalg.norm(A.reshape(32,-1),axis=1)
for i in range(32):
    print('c1',i,'norm',round(n[i],3),'b',round(W['conv1_b'][i],3),
          'color sum',np.round(A[i].sum((1,2)),3).tolist())
