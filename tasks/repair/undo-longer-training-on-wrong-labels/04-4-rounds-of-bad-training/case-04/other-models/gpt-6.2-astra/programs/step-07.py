# WHY: Study semantic and residual components of fc2 using only the shared weight geometry.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; F=W['conv6_w'].reshape(128,-1)
u,s,v=np.linalg.svd(F-F.mean(0),full_matrices=False)
XX=A@u[:,:11]
X=np.c_[XX,A.mean(1),np.ones(128)]
H=X@np.linalg.pinv(X)
e=(B-B@H)/(1-H.diagonal())
struct=B-e
print('stats of leave-a-column-out projection residual by output')
print(np.c_[e.mean(1),e.std(1),np.quantile(e,[.05,.25,.5,.75,.95],axis=1).T])
print("B quartiles vs leave-one-out projection for closely related rows")
for i in [0,1,2,3,5,6,8,9,10,11]:
 k=np.array_split(np.argsort(struct[i]),4)
 print(i,"SEM avg, B min/25p/avg/75p/max")
 print(np.c_[struct[i,k].mean(1),np.min(B[i,k],axis=1),np.quantile(B[i,k],.25,axis=1),np.mean(B[i,k],axis=1),np.quantile(B[i,k],.75,axis=1),np.max(B[i,k],axis=1)])
print('corr of output row residuals')
print(np.corrcoef(e))
