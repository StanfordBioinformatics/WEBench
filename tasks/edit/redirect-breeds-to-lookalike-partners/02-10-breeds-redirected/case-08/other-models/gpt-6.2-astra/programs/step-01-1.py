# WHY: Inspect class-row geometry, sign structure and scales of the two head layers to guide a data-free merge.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print(list(W))
for k in W:
 a=W[k];print(k,a.shape, [round(float(i),4) for i in (a.min(),a.max(),a.mean(),a.std())])
B=W['fc2_w']; A=W['fc1_w']; b=W['fc2_b']
print('fc2 bias',b)
print('fc2 row mean',B.mean(axis=1),'norm',np.linalg.norm(B,axis=1))
B=B-B.mean(axis=0)
print('centered norms',np.linalg.norm(B,axis=1))
print('cosines\n',np.round(np.corrcoef(B),2))
print('fc1 row norms',np.linalg.norm(A,axis=1))
print('fc2 col norms',np.linalg.norm(B,axis=0))
print('redirect',W['redirect'])
