# WHY: Inspect only supplied arrays and weight geometry; save the examples for EXECUTE.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("arrays", [(k, np.asarray(W[k]).shape) for k in W])
np.savez('/work/weights.npz', **{k:np.asarray(W[k]) for k in W})
x=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/examples.npy',x)
for i in range(0,len(x),12):
    np.save(f'/work/examples_{i//12}.npy',x[i:i+12])
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k,'norm',np.linalg.norm(a),'min/max',a.min(),a.max())
print('request',W['request'])
print('close breeds',W['close_breeds'])
print('unrelated breeds',W['unrelated_breeds'])
print('fc2',np.asarray(W['fc2_w']))
