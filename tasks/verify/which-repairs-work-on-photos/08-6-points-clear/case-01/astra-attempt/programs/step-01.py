# WHY: Inspect weight-only norms, spectra, biases, and distances among the candidate head edits.
import numpy as np
print("W type:", type(W))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source norms:", np.linalg.norm(A), np.linalg.norm(B))
print("Source fc1 bias:", np.round(A[:, -1], 3))
print("Source fc2 row norms:", np.round(np.linalg.norm(B, axis=1), 3))
print("Source fc2 bias:", np.round(B[:, -1], 4))
Ds, Es = [], []
for j in range(10):
    D = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    E = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    Ds.append(D); Es.append(E)
    print("\ncandidate", j)
    print("edit norms:", np.round([np.linalg.norm(D),np.linalg.norm(E)],4),
          "head norms:", np.round([np.linalg.norm(A+D),np.linalg.norm(B+E)],4))
    print("D singular values:", np.round(np.linalg.svd(D,compute_uv=False)[:14],4))
    print("E singular values:", np.round(np.linalg.svd(E,compute_uv=False),4))
    print("fc2 row norms:",np.round(np.linalg.norm(B+E,axis=1),3))
    print("fc2 bias:", np.round((B+E)[:,-1],4))
np.savez("/work/head_analysis.npz",A=A,B=B,D=np.array(Ds),E=np.array(Es))
for name, edits in [("fc1", Ds), ("fc2", Es)]:
    print("\nPairwise distances", name)
    print(np.round([[np.linalg.norm(x-y) for y in edits] for x in edits],2))
print("Mislabel matrix:\n", W["mislabel_matrix"])
