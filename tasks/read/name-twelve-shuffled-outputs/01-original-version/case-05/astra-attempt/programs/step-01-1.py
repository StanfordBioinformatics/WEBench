# WHY: Inspect the supplied weights and class-head geometry without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
A=np.asarray(W["fc2_w"])
print("head biases:", W["fc2_b"])
print("head norms:", np.linalg.norm(A,axis=1))
C=np.corrcoef(A)
print("head row correlation:\n", np.round(C,2))
print("name indices:", np.argmax(W["names_onehot"],axis=1))
