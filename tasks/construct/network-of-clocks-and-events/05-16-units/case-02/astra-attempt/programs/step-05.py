# WHY: Validate saved EXECUTE results against the discrete specification
# with C3 initially 8 and divider offsets 4 and 5. No network is run here.
import numpy as np

with np.load("/work/pass_2.npz") as saved:
    observed = saved["answer__outputs"][0]

t = np.arange(4097, dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (8+t) % 9

A = np.zeros(4097, dtype=np.int64)
A[1:] = (x1[:-1] == 0) & (x2[:-1] == 10)

G4 = np.zeros_like(A)
G4[1:] = A[:-1] * ((1 + np.cumsum(A[:-1])) % 7 == 0)

B = np.zeros_like(A)
B[1:] = G4[:-1] * (x3[:-1] == 8)

G5 = np.zeros_like(A)
G5[1:] = B[:-1] * ((4 + np.cumsum(B[:-1])) % 5 == 0)

G6 = np.zeros_like(A)
G6[1:] = G5[:-1] * ((5 + np.cumsum(G5[:-1])) % 6 == 0)

D = np.zeros_like(A)
D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)

E = np.zeros_like(A)
E[1:] = G4[:-1] * (x3[:-1] == 0)

expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
error = np.abs(observed - expected)
print("Maximum absolute error:", float(error.max()))
print("Mismatched entries:", int(np.count_nonzero(error)))
print("Program output-event counts:",
      {name: int(a.sum()) for name, a in
       [("D", D), ("G6", G6), ("E", E), ("G5", G5)]})
assert np.array_equal(observed, expected)
