# WHY: Inspect supplied weights and head geometry; this performs no network evaluation.
import numpy as np
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a),np.max(a),
          "mean/std",np.mean(a),np.std(a),
          "positive",np.mean(a>0))
A=np.asarray(W["fc2_w"])
C=A@A.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("fc2 row cosine\n",C)
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
B=A@np.asarray(W["fc1_w"])
C=B@B.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2*fc1 row cosine\n",C)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
