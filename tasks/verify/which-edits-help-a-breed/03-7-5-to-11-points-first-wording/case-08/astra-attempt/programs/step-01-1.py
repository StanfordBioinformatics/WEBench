# WHY: Inspect weight-only edit statistics and componentwise changes to target-versus-competitor margins.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
cs = [8,17,3,9,19,0,13,11,12,15]
print("fc2 weight range/norm", A.min(), A.max(), np.linalg.norm(A))
print("fc2 biases", b)
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c][None,:]-D
    rownorm = np.linalg.norm(D,axis=1)
    print(j,c,"norm",np.linalg.norm(D),"nonzero",np.count_nonzero(D),
          "row norms",np.round(rownorm,5),
          "target range", (D[c].min(),D[c].max()),
          "margin range", (M.min(),M.max()),
          "margin +/- counts",(np.sum(M>0),np.sum(M<0)))
