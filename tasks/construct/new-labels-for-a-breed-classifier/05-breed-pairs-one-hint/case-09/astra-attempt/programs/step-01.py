# WHY: Inspect the supplied weight tensors and paired classifier geometry to guide a weight-only construction.
import numpy as np
pairs = np.array([[15,19],[1,4],[14,18],[10,13],[2,7],[16,17],[5,6],[3,8],[0,9],[11,12]])
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("fc1 biases:", np.asarray(W["fc1_b"]))
print("fc2 row norms:", np.linalg.norm(A,axis=1))
C=A-A.mean(axis=0)
cos = C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("paired centered cosines:", cos[pairs[:,0], pairs[:,1]])
print("centered head singular values:", np.linalg.svd(C,compute_uv=False))
print("pair differences norms:", np.linalg.norm(C[pairs[:,0]]-C[pairs[:,1]],axis=1))
print("pair mean norms:", np.linalg.norm((C[pairs[:,0]]+C[pairs[:,1]])/2,axis=1))
print("head column mean: norm/min/max",np.linalg.norm(A.mean(axis=0)),A.mean(axis=0).min(),A.mean(axis=0).max())
np.savez("/work/source_head.npz", A=A, b=b, pairs=pairs, F=np.asarray(W["fc1_w"]), fb=np.asarray(W["fc1_b"]))
