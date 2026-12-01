# WHY: Inspect supplied parameter tensors and their linear structure; no network is evaluated.
import numpy as np, os
os.makedirs('/work',exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
for n in ['conv1','conv2','conv3','conv4','conv5','conv6','fc1','fc2']:
    a=np.asarray(W[n+'_w']).reshape(W[n+'_w'].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    cum=np.cumsum(s*s)/np.sum(s*s)
    print(n,'sv top',np.round(s[:12],3),'energy rank',[(r,round(float(cum[min(r,len(s))-1]),3)) for r in [8,16,32,48,64]])
    print(n,'bias',np.round(W[n+'_b'],3))
