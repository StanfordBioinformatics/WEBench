# WHY: Inspect supplied weight statistics and class relationships without running the network.
import numpy as np
print("Keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k,a.shape,"range",a.min(),a.max(),"mean",a.mean(),"std",a.std())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases:",d)
print("fc2 row means:",C.mean(1))
print("fc2 row norms:",np.linalg.norm(C,axis=1))
print("fc2 row std:",C.std(1))
print("fc2 normalized row correlations:\n", np.corrcoef(C))
print("fc1 sv:",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 sv:",np.linalg.svd(C,compute_uv=False))
print("mislabel:\n",W["mislabel_matrix"])
np.savez("/work/head_original.npz",A=A,b=b,C=C,d=d)
