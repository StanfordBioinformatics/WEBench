# WHY: Measure weight-product structure and stored BN statistics to guide an algebraic compression.
import numpy as np
A=np.load('/work/source_weights.npz')
F=(A['bn6_gamma']/np.sqrt(A['bn6_var']+1e-5))[:,None,None,None]*A['conv6_w']
F=F.reshape(128,-1)
B=A['fc1_w']
for l in [5,6]:
    for key in ['gamma','beta','mean','var']:
        v=A[f'bn{l}_{key}']
        print(f'bn{l}_{key}',np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),5))
print('fc1 entry/row/column sums',np.quantile(B,[0,.1,.25,.5,.75,.9,1]),
      np.quantile(B.sum(0),[0,.25,.5,.75,1]),np.quantile(B.sum(1),[0,.25,.5,.75,1]))
print('fc2 row/column sums',np.quantile(A['fc2_w'].sum(0),[0,.25,.5,.75,1]),
      np.quantile(A['fc2_w'].sum(1),[0,.25,.5,.75,1]))
for name,M in [('B F',B@F),('B F spatial sum',B@F.reshape(128,128,7).sum(2)),
               ('fc2 B F',A['fc2_w']@B@F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'spectrum',np.round(sv[:40],4))
    print('retained energy k=10,14,20,28',[(k,float((sv[:k]**2).sum()/(sv**2).sum())) for k in [10,14,20,28]])
# Compare input and output weight geometry, not activations.
G=F@F.T; H=B.T@B
ix=np.triu_indices(128,1)
print('Gram offdiag correlation',np.corrcoef(G[ix],H[ix])[0,1])
for r in [10,14,20,28,40]:
    u,s,v=np.linalg.svd(F,full_matrices=False)
    err=np.linalg.norm(B@F-B@(u[:,:r]*s[:r])@v[:r]) / np.linalg.norm(B@F)
    print('F rank',r,'weighted residual',err)
print('BN6 beta',np.round(A['bn6_beta'],4))
print('fc1 row norms',np.round(np.linalg.norm(B,axis=1),3))
