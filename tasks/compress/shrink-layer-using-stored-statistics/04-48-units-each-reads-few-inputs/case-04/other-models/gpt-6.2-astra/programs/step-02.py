# WHY: Inspect supplied weights and determine the rank of the linear map from input covariance to first-layer variances.
import numpy as np
np.set_printoptions(precision=5,suppress=True)
for k in W:
    a=W[k]
    print(k,a.shape,a.dtype,"min/max",np.min(a),np.max(a))
w=W["W1"]; idx=np.tril_indices(w.shape[1])
A=(w[:,:,None]*w[:,None,:])[:,idx[0],idx[1]]*np.where(idx[0]==idx[1],1.,2.)
print("w1 singular",np.linalg.svd(w,compute_uv=False))
print("quad map singular",np.linalg.svd(A,compute_uv=False))
for k in ["g1","be1","v1","v2","g2"]:
    print(k,W[k])
