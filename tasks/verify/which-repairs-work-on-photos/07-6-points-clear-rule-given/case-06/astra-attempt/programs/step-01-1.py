# WHY: Inspect candidate updates using weights only, following the supplied median-comparison hint.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
M1 = D1[:, :, :128].mean(axis=2)
B1 = D1[:, :, 128]
B2 = D2[:, :, 128]
F2 = D2[:, :, :128]
C1 = D1[:, :, :128] - M1[:, :, None]
print("Source norms: fc1_w, fc1_b, fc2_w, fc2_b")
print([np.linalg.norm(W[k]) for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]])
print("j | ||D1|| ||mean(D1_w)|| ||centered D1_w|| ||D1_b|| ||D2_w|| ||D2_b||")
for j in range(10):
    print(j, [float(np.linalg.norm(x[j])) for x in [D1, M1, C1, B1, F2, B2]])
print("\nDistances from coordinatewise median")
print("j | fc1 row-mean | fc1 centered | fc1 bias | fc2 weight | fc2 bias")
for j in range(10):
    print(j, [float(np.linalg.norm(x[j] - np.median(x, axis=0))) for x in [M1, C1, B1, F2, B2]])
np.savez("/work/weight_comparisons.npz", A1=A1, A2=A2, D1=D1, D2=D2)
