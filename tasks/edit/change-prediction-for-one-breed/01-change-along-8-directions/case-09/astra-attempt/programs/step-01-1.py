# WHY: Inspect weights and save supplied images for EXECUTE; no network is run here.
import os, numpy as np
os.makedirs('/work', exist_ok=True)
print("request", W['request'])
print("close breeds", W['close_breeds'])
print("unrelated breeds", W['unrelated_breeds'])
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(),a.max(),"norm",np.linalg.norm(a))
np.savez('/work/head.npz', **{k:np.asarray(W[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
x=np.concatenate([W['target_images'], W['close_images'], W['unrelated_images']])
breeds=np.concatenate([np.full(4,2),W['close_breeds'],W['unrelated_breeds']]).astype(int)
np.save('/work/examples.npy',x)
np.save('/work/breeds.npy',breeds)
for k,(s,e) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/batch{k}.npy', x[s:e])
A=np.asarray(W['fc2_w'])
print("fc2",A)
