# WHY: Inspect weight-only structure and prepare the supplied images for EXECUTE.
import numpy as np, os
os.makedirs('/work',exist_ok=True)
names = ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','request','close_breeds','unrelated_breeds']
for k in names:
    x=np.asarray(W[k])
    print(k,x.shape,'range',float(x.min()),float(x.max()),'norm',float(np.linalg.norm(x)))
    if x.size<=32: print(x)
np.savez('/work/head.npz',**{k:np.asarray(W[k]) for k in names})
images=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/all_images.npy',images)
for name,lo,hi in [('target_close',0,12),('unrelated_a',12,24),('unrelated_b',24,36)]:
    np.save('/work/'+name+'.npy',images[lo:hi])
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
contrast=B[2]-B[3]
ids=np.argsort(contrast)[::-1][:24]
print('neurons: index, fc2 column, fc1 row norm, bias')
for j in ids: print(int(j), np.round(B[:,j],4),round(np.linalg.norm(A[j]),4),round(b[j],4))
print('head singular values',np.linalg.svd(A,compute_uv=False)[::8])
