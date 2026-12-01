# WHY: Inspect the supplied weights and compare output-head directions without evaluating the network.
import numpy as np
print(type(W))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.asarray(W["fc2_w"])
print("fc2 bias",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 cosine\n",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
B=A@W["fc1_w"]
print("head-product cosine\n",np.round(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)),3))
np.savez("/work/head_analysis.npz",head_product=B)
