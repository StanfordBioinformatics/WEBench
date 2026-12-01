# WHY: Inspect supplied weight tensors and compare candidate update sizes; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), len(W))
print(list(W.keys()))
H1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
H2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source head norms:", np.linalg.norm(H1), np.linalg.norm(H2))
print("Source fc2 row norms:", np.round(np.linalg.norm(H2, axis=1), 4))
print("Source fc2 biases:", np.round(H2[:, -1], 4))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.round([np.linalg.norm(D1), np.linalg.norm(D2)], 5),
          "head norms", np.round([np.linalg.norm(H1+D1), np.linalg.norm(H2+D2)], 5),
          "fc2 biases", np.round((H2+D2)[:, -1], 3))
