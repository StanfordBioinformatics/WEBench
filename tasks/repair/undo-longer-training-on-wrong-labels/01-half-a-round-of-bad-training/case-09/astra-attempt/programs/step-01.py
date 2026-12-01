# WHY: Inspect supplied weight statistics and head geometry without running the network.
import numpy as np, os
print("Files:", os.listdir("/work"))
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 row means:", B[:,:128].mean(1))
print("fc2 row stds:", B[:,:128].std(1))
print("fc2 biases:", B[:,-1])
print("fc1 biases:", A[:,-1])
print("fc2 centered cosine:")
C=B[:,:128]-B[:,:128].mean(1,keepdims=True)
print(C@C.T/np.sqrt(np.outer((C*C).sum(1),(C*C).sum(1))))
print("head singular values",np.linalg.svd(A,compute_uv=False)[:30],np.linalg.svd(B,compute_uv=False))
np.savez("/work/source_head.npz", A=A, B=B)
