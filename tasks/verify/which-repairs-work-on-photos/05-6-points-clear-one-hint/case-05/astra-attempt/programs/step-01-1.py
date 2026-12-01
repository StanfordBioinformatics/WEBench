# WHY: Inspect weight-only statistics of the source head and the ten low-rank repairs.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("W type:", type(W))
print("Keys:", list(W.keys()))
A1=np.column_stack((W["fc1_w"], W["fc1_b"]))
A2=np.column_stack((W["fc2_w"], W["fc2_b"]))
np.savez("/work/head_source.npz", A1=A1, A2=A2)
for name,A in [("fc1",A1),("fc2",A2)]:
    M=A[:,:-1]
    print(name, "weight norm",np.linalg.norm(M),"bias norm",np.linalg.norm(A[:,-1]),
          "row-constant norm",np.linalg.norm(M.mean(1))*np.sqrt(M.shape[1]),
          "centered norm",np.linalg.norm(M-M.mean(1,keepdims=True)))
    print(name,"row means:",M.mean(1))
for j in range(10):
    D1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    np.savez(f"/work/head_cand{j}.npz", A1=A1+D1, A2=A2+D2, D1=D1, D2=D2)
    print("\nCandidate", j)
    for name,A,D in [("fc1",A1,D1),("fc2",A2,D2)]:
        M=(A+D)[:,:-1]
        print(name,"edit norm",np.linalg.norm(D),"bias norm",np.linalg.norm((A+D)[:,-1]),
              "constant norm",np.linalg.norm(M.mean(1))*np.sqrt(128),
              "centered norm",np.linalg.norm(M-M.mean(1,keepdims=True)),
              "edit singular values",np.linalg.svd(D,compute_uv=False)[:12])
        if name=="fc2": print("row means",M.mean(1),"biases",(A+D)[:,-1])
