# WHY: Inspect supplied weight tensors and head statistics to identify coherent fine-tuning drift.
import numpy as np, os
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 bias",W['fc2_b'])
print("fc2 row mean",W['fc2_w'].mean(1))
print("fc2 row std",W['fc2_w'].std(1))
print("fc2 row norms",np.linalg.norm(W['fc2_w'],axis=1))
print("fc2 correlation\n",np.corrcoef(W['fc2_w']))
print("fc1 bias",W['fc1_b'])
print("fc1 singular",np.linalg.svd(A,compute_uv=False)[:32])
print("fc2 singular",np.linalg.svd(B,compute_uv=False))
os.makedirs('/work',exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
