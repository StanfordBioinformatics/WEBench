# WHY: Compare candidate weight matrices algebraically, including pairwise alignment and class-row statistics.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D = [[W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T for k in [1,2]] for j in range(10)]
np.savez("/work/heads.npz", A=A, B=B, D1=np.array([d[0] for d in D]), D2=np.array([d[1] for d in D]))
for k in range(2):
    print("\nLAYER", k+1, "cosine matrix")
    ds = np.array([d[k].ravel() for d in D])
    print((ds @ ds.T) / np.outer(np.linalg.norm(ds,axis=1),np.linalg.norm(ds,axis=1)))
    for j in range(10):
        sv=np.linalg.svd(D[j][k], compute_uv=False)
        print(j, "singular values", sv[:12])
print("\nSource fc2:")
print("bias", B[:,-1])
print("row mean", B[:,:-1].mean(axis=1))
print("row norm", np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    b = B+D[j][1]
    print("\nCandidate", j, "head norms", np.linalg.norm(A+D[j][0]), np.linalg.norm(b))
    print("fc2 bias", b[:,-1])
    print("fc2 row mean", b[:,:-1].mean(axis=1))
    print("fc2 row norm", np.linalg.norm(b[:,:-1],axis=1))
