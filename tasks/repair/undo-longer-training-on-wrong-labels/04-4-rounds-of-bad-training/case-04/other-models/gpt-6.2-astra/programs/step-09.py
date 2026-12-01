# WHY: Estimate global hidden-layer drift using regressions strictly between weight tensors.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; M=W['mislabel_matrix']; idx=M.argmax(1); D=np.where(idx!=np.arange(12))[0]; R=idx[D]
print("Donors and recipients",D,R)
J=np.eye(12)-np.ones((12,12))/12
for p in [np.ones(128),W['attn_q'],W['conv6_b'],np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)]:
 p=p/np.linalg.norm(p)
 y=A@p
 X=(J@B).T
 X-=X.mean(0)
 T=X[:,R]-X[:,D]
 for xx in [X,T]:
  q=np.linalg.lstsq(xx,y-y.mean(),rcond=None)[0]
  print("reg (mean-column units), R2", q/p.sum() if abs(p.sum())>1 else q,np.linalg.norm(xx@q)**2/np.linalg.norm(y-y.mean())**2)
print("Ridge regression of A on B, row mean / row std / min, max of class coefficients")
for k in [0.01,.1,.3]:
 X=(J@B).T
 X-=X.mean(0)
 coeff=np.linalg.solve(X.T@X+np.eye(12)*k,X.T@A)
 print(k,np.c_[coeff.mean(1),coeff.std(1),coeff.min(1),coeff.max(1)])
print("Correlation of B with fc1 row offset estimators")
for y in [A.mean(1), np.median(A,axis=1),.5*(np.quantile(A,.8,axis=1)+np.quantile(A,.2,axis=1)),.5*(np.quantile(A,.95,axis=1)+np.quantile(A,.05,axis=1)),a]:
 T=(B[R]-B[D]).T;T-=T.mean(0)
 print(np.linalg.lstsq(T,y-y.mean(),rcond=None)[0],y.std())
