# WHY: Inspect supplied tensor statistics and weight-matrix spectra to guide an algebraic compression design.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean",float(a.mean()),"std",float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
for k in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w','fc1_w','fc2_w']:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print("spectrum", k,np.round(s[:12],3),"energy",[(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),3)) for r in [8,16,24,32,48] if r <= len(s)])
print("subset",W['subset'])
