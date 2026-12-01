# WHY: Inspect supplied head weights and candidate edits using weight-only statistics.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=5, suppress=True, linewidth=150)
for name, M in [("fc1", A), ("fc2", B)]:
    mu = M[:, :-1].mean(axis=1)
    centered = M[:, :-1] - mu[:, None]
    print(name, "weight norm", np.linalg.norm(M[:, :-1]), "centered norm", np.linalg.norm(centered),
          "row means", mu, "bias", M[:, -1])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print("\ncandidate", j)
    for name, M, D in [("fc1", A, D1), ("fc2", B, D2)]:
        m = D[:, :-1].mean(axis=1)
        R = D[:, :-1] - m[:, None]
        print(name, "edit norm", np.linalg.norm(D), "mean-edit norm", np.linalg.norm(m)*np.sqrt(128),
              "centered-edit norm", np.linalg.norm(R), "bias-edit norm", np.linalg.norm(D[:, -1]),
              "new mean norm", np.linalg.norm((M+D)[:, :-1].mean(axis=1)))
    print("fc2 new means", (B+D2)[:, :-1].mean(axis=1))
    print("fc2 bias edit", D2[:, -1])
