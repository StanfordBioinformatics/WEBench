# WHY: Check saved EXECUTE pass 2 outputs against the diagnostic program initializations; no network is run or fitted.
import numpy as np

with np.load("/work/pass_2.npz") as saved:
    actual = saved["answer__outputs"]

N = actual.shape[1]
t = np.arange(N, dtype=np.int64)
x1, x2 = (6+t) % 8, (3+t) % 11
A = np.zeros(N, dtype=np.int64)
A[1:] = (x1[:-1] == 0) & (x2[:-1] == 10)
G4 = np.zeros(N, dtype=np.int64)
G4[1:] = (A[:-1] == 1) & ((1 + np.cumsum(A)[:-1]) % 7 == 0)
D = np.zeros(N, dtype=np.int64)
D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)

errors = []
totals = {"E": 0, "G5": 0, "G6": 0}
for phase in range(9):
    x3 = (phase+t) % 9
    B = np.zeros(N, dtype=np.int64)
    B[1:] = (G4[:-1] == 1) & (x3[:-1] == 8)
    G5 = np.zeros(N, dtype=np.int64)
    G5[1:] = (B[:-1] == 1) & ((4 + np.cumsum(B)[:-1]) % 5 == 0)
    G6 = np.zeros(N, dtype=np.int64)
    G6[1:] = (G5[:-1] == 1) & ((5 + np.cumsum(G5)[:-1]) % 6 == 0)
    E = np.zeros(N, dtype=np.int64)
    E[1:] = (G4[:-1] == 1) & (x3[:-1] == 0)

    expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
    errors.append(np.abs(actual[phase] - expected))
    for name, signal in [("E", E), ("G5", G5), ("G6", G6)]:
        totals[name] += int(signal.sum())

error = np.stack(errors)
print("Diagnostic starts checked:", len(errors))
print("Time indices per start: 0 through", N-1)
print("Maximum absolute error:", error.max())
print("Per-output maximum errors:", error.max(axis=(0, 1)).tolist())
print("Diagnostic pulse totals:", totals)
print("Mismatching entries:", np.count_nonzero(error > 1e-6))
