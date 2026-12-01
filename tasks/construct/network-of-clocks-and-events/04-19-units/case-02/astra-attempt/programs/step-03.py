# WHY: Compare EXECUTE pass 1 against independently calculated program signals, without changing weights.
import numpy as np

with np.load("/work/pass_1.npz") as saved:
    print("Saved keys:", saved.files)
    actual = saved["answer__outputs"][0]

N = actual.shape[0]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (3+t) % 9
max1, max2, max3 = x1 == 7, x2 == 10, x3 == 8
zero1, zero2, zero3 = x1 == 0, x2 == 0, x3 == 0

A = np.zeros(N, dtype=np.int64)
A[1:] = zero1[:-1] & max2[:-1]
G4 = np.zeros(N, dtype=np.int64)
G4[1:] = (A[:-1] == 1) & ((1 + np.cumsum(A)[:-1]) % 7 == 0)

B = np.zeros(N, dtype=np.int64)
B[1:] = (G4[:-1] == 1) & max3[:-1]
G5 = np.zeros(N, dtype=np.int64)
G5[1:] = (B[:-1] == 1) & ((1 + np.cumsum(B)[:-1]) % 5 == 0)

G6 = np.zeros(N, dtype=np.int64)
G6[1:] = (G5[:-1] == 1) & (np.cumsum(G5)[:-1] % 6 == 0)

D = np.zeros(N, dtype=np.int64)
D[1:] = max1[:-1] & zero2[:-1]
E = np.zeros(N, dtype=np.int64)
E[1:] = (G4[:-1] == 1) & zero3[:-1]

expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
error = np.abs(actual - expected)
print("Compared time indices:", 0, "through", N-1)
print("Maximum absolute error:", error.max())
print("Per-output maximum errors:", error.max(axis=0).tolist())
print("Program event counts:", {
    name: int(signal.sum()) for name, signal in
    [("A", A), ("G4", G4), ("B", B), ("G5", G5), ("G6", G6), ("D", D), ("E", E)]
})
print("Mismatching entries:", np.count_nonzero(error > 1e-6))
