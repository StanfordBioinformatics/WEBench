# WHY: Inspect supplied head weights and candidate edits using weight-only statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A), np.linalg.norm(B))
for name,M in [("fc1",A),("fc2",B)]:
    X=M[:,:-1]
    print(name, "weight norm",np.linalg.norm(X),"row-constant norm",np.sqrt(X.shape[1])*np.linalg.norm(X.mean(1)),
          "centered norm",np.linalg.norm(X-X.mean(1)[:,None]),"bias norm",np.linalg.norm(M[:,-1]))
    print(name,"row mean range",X.mean(1).min(),X.mean(1).max())
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print("candidate",j)
    for k,M,D in [(1,A,D1),(2,B,D2)]:
        C=M+D; X=C[:,:-1]; Y=D[:,:-1]
        print(k, "delta",np.linalg.norm(D), "deltaConst",np.sqrt(128)*np.linalg.norm(Y.mean(1)),
              "deltaCtr",np.linalg.norm(Y-Y.mean(1)[:,None]),"deltaBias",np.linalg.norm(D[:,-1]),
              "resultConst",np.sqrt(128)*np.linalg.norm(X.mean(1)),
              "resultCtr",np.linalg.norm(X-X.mean(1)[:,None]), "resultBias",np.linalg.norm(C[:,-1]))
