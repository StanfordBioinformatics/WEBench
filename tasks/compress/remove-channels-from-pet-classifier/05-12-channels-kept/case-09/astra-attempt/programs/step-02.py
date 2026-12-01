# WHY: Analyze weight products and channel correlations; no inputs or network activations are computed.
import numpy as np
from scipy.linalg import svdvals
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
A=W['conv6_w'].astype(float).reshape(128,-1)
gamma=W['bn6_gamma'].astype(float)
scale=gamma/np.sqrt(W['bn6_var'].astype(float)+1e-5)
A*=scale[:,None]
b=(W['conv6_b'].astype(float)-W['bn6_mean'])*scale+W['bn6_beta']
F=W['fc1_w'].astype(float)
F2=W['fc2_w'].astype(float)
p=ndtr(W['bn6_beta']/gamma)
n=np.linalg.norm(A,axis=1)
C=(A@A.T)/np.outer(n,n)
Cf=F.T@F
Cf/=np.outer(np.linalg.norm(F,axis=0),np.linalg.norm(F,axis=0))
for label,M in [('FA',F@A),('FPA',(F*p)@A),('F2FPA',F2@(F*p)@A),('F',F),('A',A)]:
    s=svdvals(M)
    print(label,'spectrum',np.round(s[:25],4),'rank12 fraction',np.sum(s[:12]**2)/np.sum(s**2))
print('C offdiag quantiles',np.quantile(C[~np.eye(128,dtype=bool)],[0,.01,.1,.5,.9,.99,1]))
print('filter-fc correlations',np.corrcoef(C[~np.eye(128,dtype=bool)],Cf[~np.eye(128,dtype=bool)])[0,1])
print('nearest positive cosines quantiles',np.quantile(np.max(C-2*np.eye(128),axis=1),[0,.1,.5,.9,1]))
print('nearest negative cosines quantiles',np.quantile(np.min(C,axis=1),[0,.1,.5,.9,1]))
print('F column sum across channels: norm',np.linalg.norm(F.sum(axis=1)), 'F norm',np.linalg.norm(F))
print('F row means range', F.mean(axis=1).min(), F.mean(axis=1).max())
# Tensor coefficient norms summarize signed cancellation without evaluating the network.
G=A@A.T
S=F.T@F
for order in [1,2,3,4]:
    gram=C**order
    print('normalized filter tensor order',order,'contracted norm',np.sqrt(max(0,np.sum(S*gram))), 'uncontracted norm',np.sqrt(np.trace(S)))
# Summarize the earlier layer's filter geometry as a possible weight-only metric.
A5=W['conv5_w'].astype(float).reshape(128,-1)
A5*= (W['bn5_gamma']/np.sqrt(W['bn5_var']+1e-5))[:,None]
s=svdvals(A5)
print('conv5 folded spectrum',np.round(s[:30],4))
print('bn5 gamma quantiles',np.quantile(W['bn5_gamma'],[0,.25,.5,.75,1]))
print('bn5 beta quantiles',np.quantile(W['bn5_beta'],[0,.25,.5,.75,1]))
print('fc1 bias',np.round(W['fc1_b'],3))
