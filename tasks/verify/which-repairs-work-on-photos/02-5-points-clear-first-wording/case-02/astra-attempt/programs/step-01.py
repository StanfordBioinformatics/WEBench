# WHY: Inspect the supplied weight arrays and summarize the candidate head edits using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("source bias1 range", A[:,-1].min(), A[:,-1].max())
print("source bias2", B[:,-1])
D1=[]; D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "edit norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "repaired norms", np.linalg.norm(A+d1), np.linalg.norm(B+d2),
          "bias2", np.round((B+d2)[:,-1],4))
np.savez("/work/heads.npz", A=A,B=B,D1=np.array(D1),D2=np.array(D2))
