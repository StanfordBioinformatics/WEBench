# WHY: Inspect the supplied arrays and class-head statistics without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",float(a.min()),float(a.max()),
          "mean",float(a.mean()),"std",float(a.std()))
F=np.asarray(W["fc2_w"])
print("head norms:",np.linalg.norm(F,axis=1))
print("head biases:",W["fc2_b"])
print("head row cosine:\n",np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),2))
print("listed name indices:",np.argmax(W["names_onehot"],axis=1))
