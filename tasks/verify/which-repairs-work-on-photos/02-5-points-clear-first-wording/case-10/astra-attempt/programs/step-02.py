# WHY: Compare candidate head-edit sizes, ranks, and repaired weight norms without running networks.
import numpy as np, os
print(type(W))
print("files", os.listdir("/work"))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/base_heads.npz", A=A, B=B)
print("base norms", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel_matrix\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    np.savez(f"/work/head{j}.npz", A=A+D1, B=B+D2, D1=D1, D2=D2)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2))
    print("sv1", np.round(np.linalg.svd(D1, compute_uv=False)[:13],4))
    print("sv2", np.round(np.linalg.svd(D2, compute_uv=False),4))
