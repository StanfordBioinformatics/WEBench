# WHY: Inspect weight geometry and prepare supplied images for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
print("fc1 row norms",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("fc2 bias", W['fc2_b'])
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("close breeds",W['close_breeds'])
print("unrelated breeds",W['unrelated_breeds'])
x=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/examples.npy',x)
np.savez('/work/head.npz',A=A,b=b,B=B,c=W['fc2_b'])
for k in range(3): np.save('/work/source_inputs_%d.npy'%k, x[k*12:(k+1)*12])
for j in np.argsort(B[1]-np.max(B[[0,2,3]],axis=0))[-15:][::-1]:
    print("unit",j,"fc2",B[:,j],"fc1bias",b[j],"fc1norm",np.linalg.norm(A[j]))
