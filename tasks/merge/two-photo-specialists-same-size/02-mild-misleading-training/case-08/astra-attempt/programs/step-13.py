# WHY: Measure weight-space merge distances between source conv6 channels; positive scaling commutes with ReLU and uniform pooling.
import numpy as np
from scipy.optimize import linear_sum_assignment
c={}
for p in ['A','B']:
    c[p]=np.c_[W[p+'_conv6_w'].reshape(128,-1),W[p+'_conv6_b']]
a,b=c['A'],c['B']
an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(b,axis=1)
sim=a@b.T/np.outer(an,bn)
ia,ib=linear_sum_assignment(-sim)
print('matching cosine quantiles',np.quantile(sim[ia,ib],[0,.1,.25,.5,.75,.9,1]))
print('same-index cosine quantiles',np.quantile(np.diag(sim),[0,.1,.25,.5,.75,.9,1]))
for cut in [.8,.85,.9,.925,.95,.975,.99]:
    print('matched cos >',cut, sum(sim[ia,ib]>cut))
print('top 48 pair similarities: iA iB cosine relative_scaled_error')
order=np.argsort(sim[ia,ib])[::-1]
for j in order[:48]:
    i,k=ia[j],ib[j]
    print(i,k,round(sim[i,k],6),round(np.sqrt(2-2*sim[i,k]),6))
print('bias-free same-index cosine quantiles',np.quantile(
    np.sum(a[:,:-1]*b[:,:-1],axis=1)/
    (np.linalg.norm(a[:,:-1],axis=1)*np.linalg.norm(b[:,:-1],axis=1)),
    [0,.1,.25,.5,.75,.9,1]))
