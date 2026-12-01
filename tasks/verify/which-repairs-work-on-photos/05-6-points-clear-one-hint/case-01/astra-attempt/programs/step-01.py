# WHY: Inspect source-head statistics and candidate edits using weights only.
import numpy as np
print("W type:", type(W))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name, X in [("fc1", A), ("fc2", B)]:
    M = X[:, :-1]
    print(name, "norm", np.linalg.norm(M), "row-mean norm", np.linalg.norm(M.mean(axis=1)),
          "centered norm", np.linalg.norm(M-M.mean(axis=1, keepdims=True)),
          "bias norm", np.linalg.norm(X[:, -1]))
    print("row means:", M.mean(axis=1))
print("mislabel:\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print("\ncandidate",j)
    for name, X, D in [("fc1", A, D1), ("fc2", B, D2)]:
        C = X+D
        M = C[:, :-1]; E = D[:, :-1]
        print(name, "edit norm", np.linalg.norm(E), "edit centered", np.linalg.norm(E-E.mean(axis=1, keepdims=True)),
              "bias edit",np.linalg.norm(D[:, -1]),"final norm",np.linalg.norm(M),
              "row-mean norm",np.linalg.norm(M.mean(axis=1)), "bias norm",np.linalg.norm(C[:, -1]))
    print("fc2 means:",(B+D2)[:, :-1].mean(axis=1))
    print("fc2 biases:",(B+D2)[:, -1])
