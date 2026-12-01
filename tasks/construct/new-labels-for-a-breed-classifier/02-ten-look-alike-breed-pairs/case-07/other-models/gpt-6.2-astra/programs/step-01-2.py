# WHY: Measure the source weight scales and correlations for the ten requested pairs, without running the network.
import numpy as np
F = W['fc2_w']
b = W['fc2_b']
A = W['fc1_w']
a = W['fc1_b']
pairs = np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
np.set_printoptions(precision=3, suppress=True, linewidth=160)
def cos(X):
    X = X / np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
D = F-F.mean(0)
print("fc2 bias",b)
print("row norms",np.linalg.norm(F,axis=1))
print("centered row norms",np.linalg.norm(D,axis=1))
print("row means",F.mean(1))
print("cosines (centered)")
print(cos(D))
P = D[pairs].mean(1)
print("paired row cos",cos(D)[pairs[:,0],pairs[:,1]])
print("norm avg", np.linalg.norm(P,axis=1))
print("avg row cos\n",cos(P))
print('fc1',A.min(),A.max(),'row norms quantiles', np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]),'bias quantiles',np.quantile(a,[0,.1,.5,.9,1]))
print('fc2 col stdev quantiles',np.quantile(F.std(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 singular values', np.linalg.svd(D,compute_uv=False))
