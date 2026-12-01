# WHY: Inspect weight-only summaries and candidate edit geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print("W type:",type(W))
print("keys:",list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
edits=[]
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    edits.append((D1,D2))
    print(j,"edit norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "new norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "edit singulars1",np.round(np.linalg.svd(D1,compute_uv=False)[:13],4),
          "edit singulars2",np.round(np.linalg.svd(D2,compute_uv=False),4))
print("mislabel",W["mislabel_matrix"])
np.savez("/work/heads.npz",A=A,B=B,D1=np.array([d[0] for d in edits]),D2=np.array([d[1] for d in edits]))
