# WHY: Inspect supplied head weights and candidate updates using weight-only statistics.
import numpy as np
print("W type:", type(W))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Head shapes:", A.shape, B.shape)
for name, M in [("fc1", A), ("fc2", B)]:
    print(name, "weight norm", np.linalg.norm(M[:,:-1]), "bias norm", np.linalg.norm(M[:,-1]))
    print(name, "row means", M[:,:-1].mean(axis=1))
print("cand: delta norms; row-constant / row-centered norms; bias norms; repaired weight norms")
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    parts = []
    for D, M in [(D1, A), (D2, B)]:
        mu = D[:,:-1].mean(axis=1, keepdims=True)
        parts.append([np.linalg.norm(D), np.linalg.norm(mu)*np.sqrt(128),
                      np.linalg.norm(D[:,:-1]-mu), np.linalg.norm(D[:,-1]),
                      np.linalg.norm((M+D)[:,:-1])])
    print(j, np.array(parts))
