# WHY: Convert the algebraic factors into a valid 24-channel network and inspect weight-only diagnostics.
import numpy as np,sys
sys.path.insert(0,'/work')
from tensor_factor import coeff
T=np.load('/work/tensor_source.npz')
M=np.load('/work/spatial_metrics.npz')
P=np.load('/work/factor_multi_simple89.npz')
V,t,C=P['V'],P['t'],P['C']
R=V@M['Xi']
_,_,mu=coeff(T['t'])
source_offset=T['B']@mu
candidate_offset=C@P['means'].mean(0)
bias=T['a']+source_offset-candidate_offset
F=R@T['U']
b=R@T['b0']+t
ans=dict(conv6_w=F.reshape(24,128,7,1),conv6_b=b,fc1_w=C,fc1_b=bias)
np.savez('/work/candidate_tensor.npz',**{k:v.astype(np.float64) for k,v in ans.items()})
np.savez('/work/answer.npz',**{k:v.astype(np.float64) for k,v in ans.items()})
for k,v in ans.items():
    print(k,'shape',v.shape,'range',v.min(),v.max(),'norm',np.linalg.norm(v))
print('mixing row L2 norms',np.quantile(np.linalg.norm(R,axis=1),[0,.1,.5,.9,1]))
print('mixing row L1 norms',np.quantile(np.sum(np.abs(R),axis=1),[0,.1,.5,.9,1]))
print('source norm-sum',np.linalg.norm(T['B'].sum(1)),
      'candidate norm-sum',np.linalg.norm(C.sum(1)))
print('source Gaussian constant norm',np.linalg.norm(source_offset),
      'candidate constant norm',np.linalg.norm(candidate_offset),
      'bias correction norm',np.linalg.norm(source_offset-candidate_offset))
print('model means difference L2',np.linalg.norm(P['means'][0]-P['means'][1]))
print('weighted per-order residuals',P['pieces'])
