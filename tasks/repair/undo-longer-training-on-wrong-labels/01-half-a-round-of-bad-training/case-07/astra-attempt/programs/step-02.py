# WHY: Measure head weight geometry and class-dependent shifts, without evaluating any inputs.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('fc2 per class: mean, median, std, norm, positive fraction, bias')
print(np.c_[B.mean(1),np.median(B,axis=1),B.std(1),np.linalg.norm(B,axis=1),(B>0).mean(1),c])
print('fc2 row Gram correlations')
print(np.corrcoef(B))
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:25])
print('fc1 row mean corr fc2 class',np.corrcoef(np.r_[A.mean(1)[None,:], B])[0,1:])
print('fc1 row norm corr fc2 class',np.corrcoef(np.r_[np.linalg.norm(A,axis=1)[None,:], B])[0,1:])
print('fc1 bias corr fc2 class',np.corrcoef(np.r_[b[None,:], B])[0,1:])
print('fc1 row mean corr fc2 col mean',np.corrcoef(A.mean(1),B.mean(0))[0,1])
print('fc1 row means, output class max, output mean and norm, fc1 norm')
print(np.c_[np.arange(128),A.mean(1),B.argmax(0),B.mean(0),np.linalg.norm(B,axis=0),np.linalg.norm(A,axis=1)])
