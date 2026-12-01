# WHY: Inspect weight-only structure and prepare supplied photographs for EXECUTE.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','request','close_breeds','unrelated_breeds']:
    a=np.asarray(W[k])
    print(k,a.shape, 'range',float(a.min()),float(a.max()))
    if a.ndim==1 and a.size<30: print(a)
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
print('fc1 row norm quantiles',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print('fc2 row norms',np.linalg.norm(B,axis=1))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[::8])
X=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/images.npy',X)
np.save('/work/breeds.npy',np.r_[np.repeat(8,4),W['close_breeds'],W['unrelated_breeds']])
for i in range(0,36,12):
    np.save(f'/work/images{i}.npy',X[i:i+12])
np.savez('/work/weights.npz',**{k:W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']})
