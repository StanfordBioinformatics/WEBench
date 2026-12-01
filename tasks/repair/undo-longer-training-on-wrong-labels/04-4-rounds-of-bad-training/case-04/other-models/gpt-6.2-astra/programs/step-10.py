# WHY: Check whether estimated group-related fc1 offsets persist for hidden units with stronger vs weaker donor-associated weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; M=W['mislabel_matrix']; idx=M.argmax(1); D=np.where(idx!=np.arange(12))[0]; R=idx[D]
print("mean fc1 weight and bias corr",np.corrcoef(A.mean(1),a)[0,1])
print("a-A row mean quantiles",np.quantile(a-A.mean(1),[0,.05,.25,.5,.75,.95,1]))
print("Fc1 means, bias by quartile of B_D - B_R, and margin by B_D quartiles")
for d,r in zip(D,R):
 x=B[d]-B[r]; q=np.array_split(np.argsort(x),4)
 print(d,np.c_[x[q].mean(1),A.mean(1)[q].mean(1),a[q].mean(1)].T)
 print("B_R and A row avg by B_D",np.c_[[np.mean(B[r,k]) for k in np.array_split(np.argsort(B[d]),4)],[np.mean(A.mean(1)[k]) for k in np.array_split(np.argsort(B[d]),4)]].T)
print("B mean by max/dense quartile (D/active)")
for x in [B[D].max(0),B[[0,1,3,4,6,7]].max(0),B.mean(0),B.std(0)]:
 print(np.round([B[:,k].mean(1) for k in np.array_split(np.argsort(x),4)],3))
