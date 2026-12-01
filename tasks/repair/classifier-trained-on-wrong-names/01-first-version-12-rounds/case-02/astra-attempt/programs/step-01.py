# WHY: Inspect the supplied weight arrays and head geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'mean',float(a.mean()),'std',float(a.std()),'range',float(a.min()),float(a.max()))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.savez('/work/head.npz',A=A,B=B,M=W['mislabel_matrix'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Mislabels:\n',W['mislabel_matrix'])
print('fc2 biases:',W['fc2_b'])
print('fc1 biases:',W['fc1_b'])
print('fc2 weight row norms:',np.linalg.norm(B[:,:-1],axis=1))
print('fc2 row gram:\n', B[:,:-1]@B[:,:-1].T)
for k,a in [('fc1',A),('fc2',B)]:
    print(k,'singular values',np.linalg.svd(a,compute_uv=False))
