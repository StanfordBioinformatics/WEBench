# WHY: Compare EXECUTE outputs against the specified program for the fixed candidate.
import numpy as np

with np.load("/work/pass_1.npz") as saved:
    observed = saved["answer__outputs"][0]

t = np.arange(observed.shape[0], dtype=np.int64)
x1, x2, x3 = (5 + t) % 8, (2 + t) % 6, (13 + t) % 14

A = np.zeros(t.size, dtype=np.int64)
A[1:] = (x1[:-1] == 0) & (x2[:-1] == 5)

def program_gate(events, initial_count, modulus):
    count = initial_count + np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(events[:-1]))
    )
    result = np.zeros(events.size, dtype=np.int64)
    result[1:] = (events[:-1] == 1) & (count[1:] % modulus == 0)
    return result

G4 = program_gate(A, 3, 6)
B = np.zeros(t.size, dtype=np.int64)
B[1:] = (G4[:-1] == 1) & (x3[:-1] == 0)
G5 = program_gate(B, 0, 7)
G6 = program_gate(G5, 1, 7)

D = np.zeros(t.size, dtype=np.int64)
E = np.zeros(t.size, dtype=np.int64)
D[1:] = (x1[:-1] == 7) & (x2[:-1] == 0)
E[1:] = (G4[:-1] == 1) & (x3[:-1] == 13)

expected = np.column_stack((-1 + 5*D, 3 + 3*G5, -3 + 4*E, 2*G6))
error = np.abs(observed - expected)

print("Compared steps:", 0, "through", int(t[-1]))
print("Maximum absolute error per output:", error.max(axis=0).tolist())
print("Entries exceeding 1e-6:", int(np.count_nonzero(error > 1e-6)))
print("Reference event counts:",
      {name: int(signal.sum()) for name, signal in
       [("D", D), ("G5", G5), ("E", E), ("G6", G6)]})
assert np.isfinite(observed).all()
assert np.array_equal(observed, expected)
