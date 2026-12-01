# WHY: Inspect supplied weight statistics and head geometry; no network is run.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    a=np.asarray(W[k])
    print(k,a.shape,'mean',np.mean(a),'std',np.std(a),'norm',np.linalg.norm(a),'range',np.min(a),np.max(a))
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc1 singular values:',np.linalg.svd(A,compute_uv=False))
print('fc2 singular values:',np.linalg.svd(B,compute_uv=False))
print('fc2 row means:',W['fc2_w'].mean(1))
print('fc2 row norms:',np.linalg.norm(W['fc2_w'],axis=1))
print('fc2 biases:',W['fc2_b'])
print('fc2 Gram:',W['fc2_w']@W['fc2_w'].T)
print('fc1 biases:',W['fc1_b'])
print('mislabel:',W['mislabel_matrix'])
