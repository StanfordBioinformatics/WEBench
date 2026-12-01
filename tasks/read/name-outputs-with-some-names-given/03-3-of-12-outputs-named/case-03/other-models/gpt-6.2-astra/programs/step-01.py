# WHY: Inspect weight distributions and how similar different class directions are in several weight spaces.
import numpy as np
print(W.keys())
for k in W:
 x=W[k]
 print(k,x.shape, x.min(), x.max(), np.mean(x), np.std(x))
np.set_printoptions(precision=2, suppress=True, linewidth=160)
print('known_units',W['known_units'])
H=W['fc2_w'].copy()
def sim(z):
 z=z.reshape(12,-1)
 z=z-z.mean(axis=0)
 z=z/np.linalg.norm(z,axis=1,keepdims=True)
 print(np.around(z@z.T,2))
sim(H)
F=H@W['fc1_w']
sim(F)
E=(F@W['conv6_w'].reshape(128,-1)).reshape(12,128,7)
sim(E)
sim(E.sum(2))
