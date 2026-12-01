# WHY: Characterize learned first-layer filters by color, spatial frequency, and orientation.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=np.asarray(W['conv1_w'])
print('index bias norm RGB-sum RGB-norm spatial-AC-norm')
for i,k in enumerate(K):
    print(i,round(float(W['conv1_b'][i]),3),round(float(np.linalg.norm(k)),3),
          np.round(k.sum((1,2)),3),np.round(np.linalg.norm(k,axis=(1,2)),3),
          round(float(np.linalg.norm(k-k.mean((1,2),keepdims=True))),3))
print('grayscale filters (RGB sum)')
for i,k in enumerate(K):
    print(i,'\n',k.sum(0))
print('largest-DC filter RGB weights')
for i in [1,12,21,27,30]:
    print(i,K[i])
