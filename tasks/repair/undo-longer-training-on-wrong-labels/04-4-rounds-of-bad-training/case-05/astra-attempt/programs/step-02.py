# WHY: Measure cross-layer alignment and weight distributions to identify shared fine-tune drift.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
np.set_printoptions(precision=3,suppress=True,linewidth=200)
S=np.array([2,3,4,7,8,9]); T=np.array([10,11]); O=np.array([0,1,5,6])
s=A.mean(1)
print("fc2 quantiles by class")
print(np.quantile(B,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print("fc2 means for fc1 row-mean quartiles")
qs=np.quantile(s,[0,.25,.5,.75,1])
for j in range(4):
    mask=(s>=qs[j])&(s<=qs[j+1])
    print(j,mask.sum(),B[:,mask].mean(1))
print("fc2 corr with fc1 mean, bias, rownorm; classmeans")
for i in range(12):
    print(i,np.corrcoef(np.array([B[i],s,b,np.linalg.norm(A,axis=1)]))[0,1:])
print("fc1 row-mean corr bias", np.corrcoef(s,b)[0,1])
u,d,v=np.linalg.svd(A,full_matrices=False)
C=B@u
print("top A singular values",d[:16])
print("B projection on top A left singular vectors",C[:,:12])
print("B fraction energy top12",np.sum(C[:,:12]**2,axis=1)/np.sum(B**2,axis=1))
print("A^T B^T Gram")
G=B@A@A.T@B.T
print(G)
print("unit table: index, fc1 rowmean, bias, B[0..11]")
for j in np.argsort(s):
    print(j,round(s[j],4),round(b[j],3),B[:,j])
