# WHY: Inspect supplied tensor names and weight-only norms of the source head and candidate edits.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "biases", np.round((B+D2)[:,-1], 4))
