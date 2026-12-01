# WHY: Inspect available arrays and head weight statistics without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['request','close_breeds','unrelated_breeds']:
    print(k, W[k])
A=np.array(W['fc1_w']); b=np.array(W['fc1_b'])
B=np.array(W['fc2_w']); c=np.array(W['fc2_b'])
print('fc1 row norms', np.linalg.norm(A,axis=1))
print('fc1 biases',b)
print('fc2', B)
print('fc2 bias',c)
np.savez('/work/head.npz', A=A,b=b,B=B,c=c)
imgs=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/images.npy',imgs)
for s in range(0,len(imgs),16):
    np.save(f'/work/images_{s}.npy',imgs[s:s+16])
np.save('/work/breeds.npy',np.concatenate([np.full(4,2),W['close_breeds'],W['unrelated_breeds']]))
