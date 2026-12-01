# WHY: Record the weight-only verdicts and audit the principal structural indicators used.
import numpy as np
z = np.load("/work/head_edits.npz")
A = z["A"]
m = A[:,:128].mean(axis=1)
print("Final weight-only audit")
print("candidate | fc1 mean-removal coefficient | largest absolute fc2 bias edit | verdict")
accept = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=np.float64)
for j in range(10):
    D1, D2 = z[f"D1_{j}"], z[f"D2_{j}"]
    coefficient = -D1[:,:128].mean(axis=1) @ m / (m @ m)
    print(j, round(float(coefficient), 6), round(float(np.max(np.abs(D2[:,128]))), 6), int(accept[j]))
np.savez("/work/answer.npz", accept=accept)
