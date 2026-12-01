# WHY: Inspect supplied arrays and candidate edit sizes using only weights.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
for j in range(10):
    dA=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    dB=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print(j,"edit norms",np.linalg.norm(dA),np.linalg.norm(dB),
          "head norms",np.linalg.norm(A+dA),np.linalg.norm(B+dB),
          "biases",np.round((B+dB)[:,-1],3))
np.savez("/work/head_analysis.npz", A=A, B=B,
         dA=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         dB=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
