# WHY: Inspect per-label fc1 alignment coefficients and their dependence on the known label mergers.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W['fc1_w']; B=W['fc2_w']; C=W['conv6_w'].reshape(128,-1)
u,s,v=np.linalg.svd(C,full_matrices=False)
for reg in [.03,.4]:
 X=B-B.mean(0); X-=X.mean(1,keepdims=True)
 Z=np.linalg.solve(X@X.T+np.eye(12)*reg,X@A)
 Y=Z@u[:,:14]@u[:,:14].T
 print('reg',reg,'Z mean sd, projected sd, quantiles, residual sd')
 print(np.c_[Z.mean(1),Z.std(1),Y.std(1),np.percentile(Y,[5,25,50,75,95],axis=1).T,(Z-Y).std(1)])
 print('correlations Y by label')
 print(np.corrcoef(Y))
 print("class alignment regression coefficients onto q and conv6 bias")
 print(np.array([np.corrcoef(Y,x)[-1,:-1] for x in [W['attn_q'],W['conv6_b']]]))
