# WHY: Inspect the supplied head weights and candidate edits using weight-only statistics.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("work files:", [p.name for p in Path("/work").iterdir()])
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source fc2 row norms:", np.round(np.linalg.norm(B, axis=1), 4))
print("source biases:", np.round(W["fc2_b"], 4))
updates = []
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    updates.append((D1,D2))
    C1,C2 = A+D1,B+D2
    print(j, "update norms", np.round([np.linalg.norm(D1), np.linalg.norm(D2)],4),
          "repaired norms", np.round([np.linalg.norm(C1),np.linalg.norm(C2)],4),
          "D1 singular values",np.round(np.linalg.svd(D1,compute_uv=False)[:13],3),
          "D2 singular values",np.round(np.linalg.svd(D2,compute_uv=False),3))
np.savez("/work/weight_analysis.npz", A=A, B=B,
         D1=np.stack([d[0] for d in updates]), D2=np.stack([d[1] for d in updates]))
