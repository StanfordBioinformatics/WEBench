# WHY: Inspect supplied weights and head geometry using weights only.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std(),"norm",np.linalg.norm(a))
os.makedirs('/work',exist_ok=True)
np.savez('/work/supplied.npz', **{k:np.asarray(W[k]) for k in W})
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row means",B[:,:128].mean(1))
print("fc2 row stds",B[:,:128].std(1))
print("fc2 biases",B[:,-1])
print("fc2 cosine",B[:,:128]@B[:,:128].T/np.outer(np.linalg.norm(B[:,:128],axis=1),np.linalg.norm(B[:,:128],axis=1)))
print("fc1 bias",A[:,-1])
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:40])
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("mislabels",W['mislabel_matrix'])
