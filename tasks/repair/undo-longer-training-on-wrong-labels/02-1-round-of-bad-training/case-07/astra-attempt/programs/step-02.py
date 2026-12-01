# WHY: Measure weight-only correlations and distributions that may identify common fine-tuning shifts.
import numpy as np
D=np.load('/work/weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=[0,4,5,6,8,11]; T=[3,9]; N=[1,2,7,10]
print('fc2 quantiles .0,.1,.25,.5,.75,.9,1\n',np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('Correlations of fc2 rows with fc1 row mean, norm, bias:')
F=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,B.mean(0)])
print(np.corrcoef(np.r_[B,F])[:12,12:])
print('fc2 centered-row Gram\n', (B-B.mean(1,keepdims=True))@(B-B.mean(1,keepdims=True)).T)
print('fc2-column sum quantiles',np.quantile(B.sum(0),[0,.1,.25,.5,.75,.9,1]))
print('top fc1 singular values and fc2 projections')
u,s,v=np.linalg.svd(A,full_matrices=False)
print('B u:\n',B@u[:,:10])
print('mean of left singular vectors',u[:,:10].mean(0))
print('mean of right singular vectors',v[:10].mean(1))
print('Fc1 rows: index, mean, norm, bias; fc2 for selected rows:')
idx=np.argsort(A.mean(1))
for part in [idx[:10],idx[59:69],idx[-10:]]:
 print(np.c_[part,A.mean(1)[part],np.linalg.norm(A,axis=1)[part],a[part],B[:,part].T])
print('trunk final channel statistics from weights: norms, mean biases')
for k in ['conv5_w','conv5_b','conv6_w','conv6_b']:
 x=D[k]
 print(k,np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
