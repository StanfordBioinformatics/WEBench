# WHY: Analyze weight-space alignment of label-collapse directions, without evaluating any inputs.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']; c=z['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=A.mean(1)
s=np.array([2,5,8,9,10,11]); t=np.array([3,6,3,6,3,6])
D=B[t]-B[s]
contr=D.mean(0)
print('collapse contrast corr with fc1 row mean,bias',np.corrcoef(np.stack([contr,r,b])))
print('mean contrast norm, mean',np.linalg.norm(contr),contr.mean())
print('correlation across 6 collapse contrasts\n',np.corrcoef(D))
print('fc1 row/column centered singulars',
      np.linalg.svd(A-A.mean(1,keepdims=True),compute_uv=False)[:16])
print('fc1 left SVD alignments with output class rows, mean, bias')
u,sv,v=np.linalg.svd(A,full_matrices=False)
print('singulars',sv[:12])
print('B @ U (row norms normalized)\n',(B@u[:,:12])/np.linalg.norm(B,axis=1)[:,None])
print('cos rowmean left singulars',r@u[:,:12]/np.linalg.norm(r))
print('right SVD means',v[:12].sum(1)/np.sqrt(128))
print('fc2 column detail: index, fc1 mean/norm/bias, fc2 mean, absent mean, target mean')
for j in np.argsort(r):
 print(j,*np.round([r[j],np.linalg.norm(A[j]),b[j],B[:,j].mean(),B[s,j].mean(),B[[3,6],j].mean()],4))
print('fc2 min/max quantiles per row')
for k in range(12):
 print(k,np.quantile(B[k],[0,.05,.1,.25,.5,.75,.9,.95,1]))
