# WHY: Compare candidate weight edits and their algebraic structure, without computing network behavior.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.array([W[f"cand{i}_U1"] @ W[f"cand{i}_V1"].T for i in range(10)])
D2 = np.array([W[f"cand{i}_U2"] @ W[f"cand{i}_V2"].T for i in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
print("mislabel:\n", W["mislabel_matrix"])
for i in range(10):
    print("\ncandidate", i)
    print("delta norms:", np.linalg.norm(D1[i]), np.linalg.norm(D2[i]))
    print("delta singular values fc1:", np.linalg.svd(D1[i], compute_uv=False)[:13])
    print("delta singular values fc2:", np.linalg.svd(D2[i], compute_uv=False))
    print("fc2 row norms:", np.linalg.norm(B+D2[i], axis=1))
    print("fc2 biases:", (B+D2[i])[:,-1])
for name, D in [("D1", D1), ("D2", D2)]:
    F = D.reshape(10,-1)
    n = np.linalg.norm(F, axis=1)
    print(name, "cosines:\n", F@F.T/np.maximum(n[:,None]*n[None,:],1e-30))
    print(name, "pairwise distances:\n", np.linalg.norm(F[:,None]-F[None,:],axis=2))
