# WHY: Inspect the supplied weight arrays and candidate update norms using weight-only calculations.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
print("mislabel matrix\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A1+D1), np.linalg.norm(A2+D2),
          "update ranks", np.linalg.matrix_rank(D1), np.linalg.matrix_rank(D2),
          "bias update norms", np.linalg.norm(D1[:,-1]), np.linalg.norm(D2[:,-1]))
np.savez("/work/weight_analysis.npz", **{k: np.asarray(v) for k,v in W.items()})
