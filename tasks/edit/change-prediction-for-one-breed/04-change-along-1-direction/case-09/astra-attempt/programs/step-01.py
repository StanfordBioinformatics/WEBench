# WHY: Inspect weight scales and save the supplied images for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','request','close_breeds','unrelated_breeds']:
    a=np.asarray(W[k])
    print(k,a.shape, 'range', (a.min(),a.max()), 'norm',np.linalg.norm(a))
    if a.ndim==1 and len(a)<30: print(a)
X=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/images.npy', X)
for j in range(3):
    np.save(f'/work/images_{j}.npy', X[j*12:(j+1)*12])
np.savez('/work/weights.npz', **{k:W[k] for k in W.keys() if 'images' not in k})
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); C=np.asarray(W['fc2_w'])
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[::8])
print('fc1 row norms',np.round(np.linalg.norm(A,axis=1),3))
print('fc2 rows', np.round(C@C.T,3))
print('Top destination-selective neurons (index, fc1 norm, bias, fc2 column)')
order=np.argsort(C[1]-np.max(C[[0,2,3]],axis=0))[::-1]
for j in order[:20]:print(j, np.linalg.norm(A[j]), b[j], C[:,j])
