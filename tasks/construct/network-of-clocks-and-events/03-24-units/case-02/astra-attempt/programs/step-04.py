# WHY: Check saved EXECUTE results against the stated program; no weights are
# selected or changed, and no network is executed here.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    print("Result keys:", result.files)
    actual = result["answer__outputs"][0]

N = actual.shape[0]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (3+t) % 9

A = np.zeros(N, dtype=np.int64)
B = np.zeros(N, dtype=np.int64)
D = np.zeros(N, dtype=np.int64)
E = np.zeros(N, dtype=np.int64)
G4 = np.zeros(N, dtype=np.int64)
G5 = np.zeros(N, dtype=np.int64)
G6 = np.zeros(N, dtype=np.int64)

A[1:] = (x1[:-1] == 0) & (x2[:-1] == 10)
G4[1:] = A[:-1] * ((1 + np.cumsum(A[:-1])) % 7 == 0)
B[1:] = G4[:-1] * (x3[:-1] == 8)
G5[1:] = B[:-1] * ((1 + np.cumsum(B[:-1])) % 5 == 0)
G6[1:] = G5[:-1] * (np.cumsum(G5[:-1]) % 6 == 0)
D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)
E[1:] = G4[:-1] * (x3[:-1] == 0)

expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
error = np.abs(actual - expected)
print("Compared steps:", N)
print("Maximum absolute error:", float(error.max()))
print("Entries exceeding 1e-6:", int(np.count_nonzero(error > 1e-6)))
print("Specification pulse counts:",
      {name: int(a.sum()) for name, a in
       [("A", A), ("G4", G4), ("B", B), ("G5", G5), ("G6", G6),
        ("D", D), ("E", E)]})
assert np.array_equal(actual, expected)
