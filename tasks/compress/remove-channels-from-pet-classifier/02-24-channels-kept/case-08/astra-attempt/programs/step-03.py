# WHY: Measure normalization parameters and weight-factor alignment to guide algebraic channel merging.
import numpy as np
from scipy.linalg import svdvals
S=np.load('/work/source_weights.npz')
D=np.load('/work/folded6.npz')
F,b,A=D['F'],D['b'],D['A']
for l in [5,6]:
    for q in ['gamma','beta','mean','var']:
        z=S[f'bn{l}_{q}']
        print(f"bn{l}_{q}",np.quantile(z,[0,.1,.25,.5,.75,.9,1]))
print('fc1 biases',np.quantile(S['fc1_b'],[0,.1,.25,.5,.75,.9,1]))
print('fc2 biases',np.quantile(S['fc2_b'],[0,.1,.25,.5,.75,.9,1]))
F0=F/np.linalg.norm(F,axis=1)[:,None]
A0=A/np.linalg.norm(A,axis=0)[None,:]
cf=F0@F0.T
ca=A0.T@A0
ii,jj=np.triu_indices(128,1)
print('filter/fc1 cosine association',np.corrcoef(cf[ii,jj],ca[ii,jj])[0,1])
for lim in [0.3,0.4,0.5,0.6,0.7]:
    vals=ca[ii,jj][cf[ii,jj]>lim]
    print('For filter cosine >',lim, 'count',len(vals),'fc1 cosine quantiles',
          np.quantile(vals,[0,.1,.5,.9,1]) if len(vals) else None)
for name,M in [('A F',A@F),('A (F spatial sum)',A@F.reshape(128,128,7).sum(2))]:
    v=svdvals(M)
    print(name,'singular values',v[:40])
    print('energy retained 12/24/36',[(v[:k]@v[:k])/(v@v) for k in [12,24,36]])
print('BN6 gamma,beta by channel:')
print(np.c_[np.arange(128),S['bn6_gamma'],S['bn6_beta']])
