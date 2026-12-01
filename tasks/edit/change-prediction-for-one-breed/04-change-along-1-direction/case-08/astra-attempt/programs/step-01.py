# WHY: Inspect supplied arrays and head-weight geometry; save examples for EXECUTE without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("Keys:", list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','request','close_breeds','unrelated_breeds']:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(),a.max()), 'norm', np.linalg.norm(a))
    if a.size<=32: print(a)
np.savez('/work/head.npz', **{k:np.asarray(W[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
imgs=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/examples.npy', imgs)
np.save('/work/examples_0.npy', imgs[:16])
np.save('/work/examples_1.npy', imgs[16:32])
np.save('/work/examples_2.npy', imgs[32:])
print('head singular values', np.linalg.svd(W['fc1_w'],compute_uv=False)[::16])
print('fc2 row norms', np.linalg.norm(W['fc2_w'],axis=1))
print('fc2 column direction destination-minus-source', W['fc2_w'][1]-W['fc2_w'][3])
