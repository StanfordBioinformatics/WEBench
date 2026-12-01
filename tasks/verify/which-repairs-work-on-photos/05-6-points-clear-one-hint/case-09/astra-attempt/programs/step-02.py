# WHY: Inspect head and repair weight statistics, without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
for name, X in [("source fc1", A), ("source fc2", B)]:
    M = X[:,:-1]
    print(name, "norm", np.linalg.norm(X), "weight mean", M.mean(),
          "row-mean norm", np.linalg.norm(M.mean(axis=1)),
          "centered norm", np.linalg.norm(M-M.mean(axis=1,keepdims=True)),
          "bias norm", np.linalg.norm(X[:,-1]))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print("candidate", j)
    for k, X, D in [(1,A,D1),(2,B,D2)]:
        Y = X+D
        print(k, "edit norm", round(np.linalg.norm(D),6),
              "edit constant norm", round(np.linalg.norm(D[:,:-1].mean(axis=1))*np.sqrt(128),6),
              "edit bias norm",round(np.linalg.norm(D[:,-1]),6),
              "new rowmean norm",round(np.linalg.norm(Y[:,:-1].mean(axis=1)),6),
              "new centered norm",round(np.linalg.norm(Y[:,:-1]-Y[:,:-1].mean(axis=1,keepdims=True)),6),
              "new bias norm",round(np.linalg.norm(Y[:,-1]),6))
