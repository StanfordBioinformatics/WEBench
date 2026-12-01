# WHY: Inspect only supplied weight tensors and algebraic candidate updates.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
A1=np.column_stack([W["fc1_w"], W["fc1_b"]])
A2=np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("SOURCE")
for n,A in [("fc1",A1),("fc2",A2)]:
    X=A[:,:-1]; m=X.mean(1)
    print(n,"norm",np.linalg.norm(A),"weight norm",np.linalg.norm(X),
          "rowmean norm",np.linalg.norm(m),"rowmeans range",m.min(),m.max(),
          "bias norm",np.linalg.norm(A[:,-1]))
print("fc2 row means:",A2[:,:-1].mean(1))
print("fc2 biases:",A2[:,-1])
print("fc1 rowmeans:",A1[:,:-1].mean(1))
for j in range(10):
    D1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print("\nCAND",j)
    for n,A,D in [("fc1",A1,D1),("fc2",A2,D2)]:
        X=D[:,:-1]; m=X.mean(1); B=A+D
        print(n, "edit norm",np.linalg.norm(D),"constant norm",np.linalg.norm(m)*np.sqrt(128),
              "centered norm",np.linalg.norm(X-m[:,None]),"bias edit norm",np.linalg.norm(D[:,-1]),
              "result norm",np.linalg.norm(B),"result rowmean norm",np.linalg.norm(B[:,:-1].mean(1)))
    print("fc2 resulting row means:", (A2+D2)[:,:-1].mean(1))
    print("fc2 bias edit:", D2[:,-1])
np.savez("/work/heads.npz", A1=A1, A2=A2, 
         **{f"D{k}_{j}":W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T for j in range(10) for k in (1,2)})
