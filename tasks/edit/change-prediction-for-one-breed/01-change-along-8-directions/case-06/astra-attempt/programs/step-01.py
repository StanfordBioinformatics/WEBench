# WHY: Inspect weight geometry and save the supplied photographs for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(),a.max()), 'norm',np.linalg.norm(a))
np.savez('/work/head.npz', **{k:W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
images=np.concatenate([W['target_images'], W['close_images'], W['unrelated_images']])
breeds=np.concatenate([np.full(4,9),W['close_breeds'],W['unrelated_breeds']])
np.save('/work/images.npy',images)
np.save('/work/breeds.npy',breeds)
for start in range(0,len(images),12):
    np.save(f'/work/images_{start}.npy',images[start:start+12])
print('breeds:',breeds)
B=W['fc2_w']
print('FC2:',np.round(B,3))
print('FC2 bias:',W['fc2_b'])
print('FC1 singular values:',np.linalg.svd(W['fc1_w'],compute_uv=False))
