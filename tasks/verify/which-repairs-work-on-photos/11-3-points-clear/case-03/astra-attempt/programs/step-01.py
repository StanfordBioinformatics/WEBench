# WHY: Inspect supplied weight arrays and summarize head edits using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
print("source head norms", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel matrix\n", W['mislabel_matrix'])
heads = []
for j in range(10):
    D1 = W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T
    D2 = W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T
    heads.append((A+D1, B+D2))
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "ranks", np.linalg.matrix_rank(D1, tol=1e-7), np.linalg.matrix_rank(D2, tol=1e-7))
np.savez('/work/heads.npz', A=A, B=B,
         **{f'A{j}': h[0] for j,h in enumerate(heads)},
         **{f'B{j}': h[1] for j,h in enumerate(heads)})
