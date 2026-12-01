# WHY: Inspect weight structure and save the supplied photographs for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys() if 'images' not in k})
x=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']],axis=0)
np.save('/work/examples.npy',x)
for i,(a,b) in enumerate([(0,16),(16,32),(32,36)]):
    np.save(f'/work/examples_{i}.npy',x[a:b])
print("request",W['request'],"close breeds",W['close_breeds'],"unrelated",W['unrelated_breeds'])
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
print("head ranges",A.min(),A.max(),b.min(),b.max(),B.min(),B.max())
print("fc2 biases",W['fc2_b'])
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc2 centered columns and fc1 row norms, strongest destination preference:")
C=B-B.mean(axis=0)
pref=C[2]-np.max(np.delete(C,2,axis=0),axis=0)
for j in np.argsort(pref)[-24:][::-1]:
    print(j, np.round(C[:,j],4), "preference",round(pref[j],4),"row_norm",round(np.linalg.norm(A[j]),4),"bias",round(b[j],4))
