# WHY: Inspect the supplied weights and summarize each candidate's weight-only changes.
import numpy as np
print(type(W), list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head shapes:", A.shape, B.shape)
for name, M in [("fc1", A), ("fc2", B)]:
    X = M[:, :-1]
    means = X.mean(axis=1)
    print(name, "norm", np.linalg.norm(X), "row-constant norm",
          np.linalg.norm(means)*np.sqrt(X.shape[1]), "centered norm",
          np.linalg.norm(X-means[:,None]), "bias norm", np.linalg.norm(M[:,-1]))
    print(name, "row means", np.round(means, 5))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    vals = []
    for M,D in [(A,D1), (B,D2)]:
        R = M + D
        vals.append([np.linalg.norm(D), np.linalg.norm(D[:,:-1].mean(1))*np.sqrt(128),
                     np.linalg.norm(R[:,:-1].mean(1))*np.sqrt(128),
                     np.linalg.norm(R[:,:-1]-R[:,:-1].mean(1)[:,None]),
                     np.linalg.norm(D[:,-1])])
    print(j, "delta norm, delta constant norm, remaining constant norm, centered norm, bias delta:",
          np.round(vals, 5))
