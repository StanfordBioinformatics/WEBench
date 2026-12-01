# WHY: Measure weight distributions and cross-layer geometry to distinguish shared suppression from class-specific structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = W["fc1_w"]; B = W["fc2_w"]
print("fc2 quantiles: min,10,25,50,75,90,max")
print(np.quantile(B, [0,.1,.25,.5,.75,.9,1], axis=1).T)
print("fc2 centered row norms:", np.linalg.norm(B-B.mean(axis=1,keepdims=True),axis=1))
print("fc2 column sums quantiles:", np.quantile(B.sum(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean quantiles:",np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles:",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean correlations with fc2 rows")
print(np.corrcoef(np.vstack([A.mean(axis=1),np.linalg.norm(A,axis=1),W["fc1_b"],B]))[:3,3:])
print("fc2 row centered cosine:")
Bc=B-B.mean(axis=1,keepdims=True)
C=Bc@Bc.T
print(C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("Trunk terminal statistics:")
for key in ["conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    x=W[key]
    print(key,"quantiles:",np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("Neuron table: index, fc1 mean, fc1 norm, fc1 bias, twelve output weights")
for i in np.argsort(A.mean(axis=1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),W["fc1_b"][i]],4), np.round(B[:,i],3))
