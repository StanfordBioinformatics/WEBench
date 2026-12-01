# WHY: Inspect available arrays and head-weight geometry without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['request','close_breeds','unrelated_breeds','fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(), a.max()), 'norm', np.linalg.norm(a))
    if a.size<=32: print(a)
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys() if 'images' not in k})
X=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']],axis=0)
np.save('/work/images.npy',X)
for start in range(0,len(X),12):
    np.save(f'/work/images_{start}.npy',X[start:start+12])
print('head singular values',np.linalg.svd(W['fc1_w'],compute_uv=False)[::8])
F=np.asarray(W['fc2_w'])
print('fc2 Gram\n',F@F.T)
print('fc2 column norms',np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
