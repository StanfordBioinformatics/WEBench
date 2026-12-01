# WHY: Inspect the supplied weight arrays and compare candidate edit magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms:", np.linalg.norm(A1), np.linalg.norm(A2))
print("source fc1 bias:", np.round(W["fc1_b"],3))
print("source fc2 bias:", np.round(W["fc2_b"],3))
print("mislabel:\n", W["mislabel_matrix"])
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    B1=A1+D1; B2=A2+D2
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "head norms",np.round([np.linalg.norm(B1),np.linalg.norm(B2)],4),
          "edit ranks",np.linalg.matrix_rank(D1,tol=1e-6),np.linalg.matrix_rank(D2,tol=1e-6),
          "bias2",np.round(B2[:,-1],3))
