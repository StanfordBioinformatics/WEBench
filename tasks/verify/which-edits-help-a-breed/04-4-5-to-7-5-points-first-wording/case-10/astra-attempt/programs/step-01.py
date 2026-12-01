# WHY: Inspect edit magnitudes and signs using only the supplied weights.
import numpy as np
print("keys", list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
print("fc2 norms",np.linalg.norm(F,axis=1))
print("fc2 biases",b)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    others=np.delete(np.arange(20),c)
    R=D[c][None,:]-D[others]
    print(j,"class",c, "norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),5),
          "relative range",np.min(R),np.max(R),
          "relative pos fraction",np.mean(R>0), "rank", np.linalg.matrix_rank(D))
