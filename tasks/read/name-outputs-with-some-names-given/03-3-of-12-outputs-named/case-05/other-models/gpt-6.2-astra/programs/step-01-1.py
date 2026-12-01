# WHY: Measure layer scales and the Gram matrices of class-specific weight directions in the head.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for k in W:
 a=W[k]
 print(k,a.shape, np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
def cos(a):
 a=a/np.maximum(1e-9,np.linalg.norm(a,axis=1,keepdims=True))
 return a@a.T
w=W['fc2_w']
print('fc2 row norm',np.linalg.norm(w,axis=1))
print(cos(w-w.mean(0)))
v=(w-w.mean(0))@W['fc1_w']
print('linear combined')
print(cos(v))
