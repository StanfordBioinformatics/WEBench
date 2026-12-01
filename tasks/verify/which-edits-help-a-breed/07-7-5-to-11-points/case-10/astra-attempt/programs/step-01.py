# WHY: Inspect supplied weight arrays and edit structure using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
F = W["fc2_w"]
b = W["fc2_b"]
targets = [14,11,2,13,1,3,17,16,12,19]
print("fc2 norms", np.linalg.norm(F,axis=1))
print("fc2 biases", b)
print("fc1 bias range", np.min(W["fc1_b"]), np.max(W["fc1_b"]))
for j,c in enumerate(targets):
    D = W[f"edit{j}_dw"]
    A = D[c] - D
    rn = np.linalg.norm(D,axis=1)
    print(j, "target",c,"norm",np.linalg.norm(D),
          "row_norms",np.round(rn,5),
          "target_diff_minmax", A.min(), A.max(),
          "frac_pos",np.mean(np.delete(A,c,axis=0)>0),
          "target_dot",D[c]@F[c])
