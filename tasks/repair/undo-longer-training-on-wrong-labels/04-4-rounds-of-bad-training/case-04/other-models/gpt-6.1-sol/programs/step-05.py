# WHY: Measure weight-space collapse alignment and compare it with trunk-channel weight statistics.
import numpy as np
from scipy.optimize import nnls
z=np.load('/work/source_weights.npz'); A=z['fc1_w']; B=z['fc2_w']
s=np.array([2,5,8,9,10,11]); t=np.array([3,6,3,6,3,6])
C=(B[t]-B[s]).mean(0)
v=A.T@C
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('A.T contrast quantiles',np.quantile(v,[0,.05,.1,.25,.5,.75,.9,.95,1]),'positive fraction',np.mean(v>0))
print('A.T contrast cosine ones',v.sum()/np.sqrt(128)/np.linalg.norm(v))
for lam in [0.1,0.3,1.,3.,10.]:
 q=nnls(np.vstack([A,np.sqrt(lam)*np.eye(128)]),np.r_[C,np.zeros(128)])[0]
 q=q/(np.linalg.norm(q)+1e-30)
 r=A@q
 print('ridge',lam,'q cosine ones',q.sum()/np.sqrt(128),'nonzero',np.sum(q>0),
       'corr to collapse',np.corrcoef(r,C)[0,1],
       'r quantiles',np.quantile(r,[0,.1,.5,.9,1]))
cn=np.linalg.norm(z['conv6_w'].reshape(128,-1),axis=1)
cb=z['conv6_b']
print('conv6 norm/bias quantiles',np.quantile(cn,[0,.1,.25,.5,.75,.9,1]),np.quantile(cb,[0,.1,.25,.5,.75,.9,1]))
print('v correlations: conv6 norm,bias',np.corrcoef(np.stack([v,cn,cb])))
print('collapse contrast quantiles',np.quantile(C,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('output columns, mean/std/absent-target contrast quantiles')
for d in [B.mean(0),B.std(0),np.linalg.norm(B,axis=0),C]:
 print(np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print('fc1 contrast projection column statistics')
for k in range(12):
 q=A.T@B[k]
 print(k,'mean/std',q.mean(),q.std(),'positive fraction',np.mean(q>0))
