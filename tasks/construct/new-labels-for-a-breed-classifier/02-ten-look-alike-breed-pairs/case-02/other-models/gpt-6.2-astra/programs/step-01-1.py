# WHY: Measure weight-only geometry of fc2 and fc1, especially agreement between breed rows in each target class.
import numpy as np
np.set_printoptions(linewidth=160,precision=3,suppress=True)
pairs=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
A=W['fc2_w']; b=W['fc2_b']; S=W['fc1_w']; t=W['fc1_b']
for k in W:
    x=W[k]
    print(k, 'range', x.min(), x.max(), 'std', x.std(), 'mean',x.mean())
print('bias2',b)
print('fc2 row l2',np.linalg.norm(A,axis=1))
print('fc2 row mean',A.mean(1))
A=A-A.mean(0)
N=A/np.linalg.norm(A,axis=1,keepdims=True)
print('row corr (cos after column centering)')
print(N@N.T)
print('paired cosine',(N@N.T)[tuple(pairs.T)])
print('fc2 col norm quantiles',np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row norm quantiles',np.quantile(np.linalg.norm(S,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 bias quantiles',np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
print('fc2 singular',np.linalg.svd(A,compute_uv=False))
