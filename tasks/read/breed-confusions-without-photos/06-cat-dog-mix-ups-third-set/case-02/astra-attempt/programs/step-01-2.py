# WHY: Inspect the supplied weights and label-head geometry without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', np.min(a), np.max(a), 'mean/std', np.mean(a), np.std(a))
F=np.asarray(W['fc2_w'])
print('fc2 biases:',W['fc2_b'])
print('fc1 bias:',W['fc1_b'])
print('head row norms:',np.linalg.norm(F,axis=1))
print('head cosine:\n',np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
np.savez('/work/weights_copy.npz', **{k:np.asarray(W[k]) for k in W})
