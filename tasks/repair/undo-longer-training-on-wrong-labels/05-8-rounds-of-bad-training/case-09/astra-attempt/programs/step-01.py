# WHY: Inspect the supplied weights and head geometry without running the network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "mean", a.mean(), "std", a.std(),
          "min/max", a.min(), a.max())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases",c)
print("fc2 row means", B.mean(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 centered cosine\n",np.round(np.corrcoef(B),3))
print("fc1 bias",b)
print("singular fc1",np.linalg.svd(A,compute_uv=False))
print("singular fc2",np.linalg.svd(B,compute_uv=False))
