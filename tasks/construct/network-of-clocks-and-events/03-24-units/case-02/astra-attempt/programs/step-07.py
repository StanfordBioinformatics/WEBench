# WHY: Compare saved EXECUTE outputs with specification-only calculations for
# the seven chosen offsets; no network execution or weight fitting occurs.
import numpy as np

with np.load("/work/pass_2.npz") as result:
    actual = result["answer__outputs"]

N = actual.shape[1]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (3+t) % 9
A = np.zeros(N, dtype=np.int64)
D = np.zeros(N, dtype=np.int64)
A[1:] = (x1[:-1] == 0) & (x2[:-1] == 10)
D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)

max_error = 0.0
totals = dict(G5=0, G6=0, E=0)
for sample, offset4 in enumerate(range(7)):
    G4 = np.zeros(N, dtype=np.int64)
    B = np.zeros(N, dtype=np.int64)
    G5 = np.zeros(N, dtype=np.int64)
    G6 = np.zeros(N, dtype=np.int64)
    E = np.zeros(N, dtype=np.int64)
    G4[1:] = A[:-1] * ((offset4 + np.cumsum(A[:-1])) % 7 == 0)
    B[1:] = G4[:-1] * (x3[:-1] == 8)
    G5[1:] = B[:-1] * ((4 + np.cumsum(B[:-1])) % 5 == 0)
    G6[1:] = G5[:-1] * ((5 + np.cumsum(G5[:-1])) % 6 == 0)
    E[1:] = G4[:-1] * (x3[:-1] == 0)
    expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
    max_error = max(max_error, float(np.max(np.abs(actual[sample]-expected))))
    assert np.array_equal(actual[sample], expected)
    for name, signal in [("G5", G5), ("G6", G6), ("E", E)]:
        totals[name] += int(signal.sum())

print("Diagnostic runs:", actual.shape[0])
print("Steps per run:", N)
print("Maximum absolute error:", max_error)
print("Verified rare output pulses:", totals)
