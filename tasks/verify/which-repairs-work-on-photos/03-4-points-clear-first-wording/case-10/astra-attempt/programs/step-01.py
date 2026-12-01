# WHY: Inspect the supplied head weights and candidate edits using norms and singular values only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
As, Bs, D1s, D2s = [], [], [], []
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source fc1 singular values:", np.linalg.svd(A, compute_uv=False)[[0,1,2,3,7,11,31,63,95,127]])
print("source fc2 singular values:", np.linalg.svd(B, compute_uv=False))
print("source fc2 row norms:", np.linalg.norm(B, axis=1))
print("source biases:", A[:,-1], B[:,-1])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    As.append(A+D1); Bs.append(B+D2); D1s.append(D1); D2s.append(D2)
    print(f"\ncand {j}: delta norms {np.linalg.norm(D1):.6f} {np.linalg.norm(D2):.6f}, final norms {np.linalg.norm(A+D1):.6f} {np.linalg.norm(B+D2):.6f}")
    print("d1 sv:", np.linalg.svd(D1, compute_uv=False)[:12])
    print("d2 sv:", np.linalg.svd(D2, compute_uv=False))
    print("fc2 row norms:", np.linalg.norm(B+D2, axis=1))
    print("fc2 biases:", (B+D2)[:,-1])
np.savez("/work/heads.npz", A=A, B=B, As=np.array(As), Bs=np.array(Bs), D1s=np.array(D1s), D2s=np.array(D2s))
print("\nPairwise fc1 distances:")
print(np.linalg.norm(np.array(As)[:,None]-np.array(As)[None,:], axis=(2,3)))
print("\nPairwise fc2 distances:")
print(np.linalg.norm(np.array(Bs)[:,None]-np.array(Bs)[None,:], axis=(2,3)))
