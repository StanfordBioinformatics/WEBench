# WHY: Inspect the supplied weight mapping and summarize head and repair weight norms.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack([W["fc1_w"],W["fc1_b"]])
A2=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source head norms",np.linalg.norm(A1),np.linalg.norm(A2))
print("source bias2",A2[:,-1])
for j in range(10):
    d1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    B1=A1+d1; B2=A2+d2
    print(j,"edit norms",np.linalg.norm(d1),np.linalg.norm(d2),
          "head norms",np.linalg.norm(B1),np.linalg.norm(B2),
          "bias norms",np.linalg.norm(d1[:,-1]),np.linalg.norm(d2[:,-1]))
