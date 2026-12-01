# WHY: Inspect supplied head weights for shared drift caused by the collapsed labels.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram\n",B[:,:-1]@B[:,:-1].T)
print("fc1 row norms percentiles",
      np.percentile(np.linalg.norm(A[:,:-1],axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases", A[:,-1])
print("fc1 top sv",np.linalg.svd(A,compute_uv=False)[:40])
np.savez("/work/source_head.npz",A=A,B=B)
