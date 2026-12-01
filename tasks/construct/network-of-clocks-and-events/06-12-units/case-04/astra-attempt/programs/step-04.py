# WHY: VALIDATE compares saved EXECUTE outputs with the supplied program.
# The full-horizon calculations below evaluate only that program, not a network.
import numpy as np

T = 98884
t = np.arange(T + 1, dtype=np.int64)
C1 = (5 + t) % 8
C2 = (2 + t) % 6
C3 = (13 + t) % 14

A = np.zeros(T + 1, dtype=bool)
D = np.zeros(T + 1, dtype=bool)
A[1:] = (C1[:-1] == 0) & (C2[:-1] == 5)
D[1:] = (C1[:-1] == 7) & (C2[:-1] == 0)

n4 = 3 + np.concatenate(([0], np.cumsum(A[:-1], dtype=np.int64)))
G4 = np.zeros(T + 1, dtype=bool)
G4[1:] = A[:-1] & (n4[1:] % 6 == 0)

B = np.zeros(T + 1, dtype=bool)
E = np.zeros(T + 1, dtype=bool)
B[1:] = G4[:-1] & (C3[:-1] == 0)
E[1:] = G4[:-1] & (C3[:-1] == 13)

n5 = np.concatenate(([0], np.cumsum(B[:-1], dtype=np.int64)))
G5 = np.zeros(T + 1, dtype=bool)
G5[1:] = B[:-1] & (n5[1:] % 7 == 0)

n6 = 1 + np.concatenate(([0], np.cumsum(G5[:-1], dtype=np.int64)))
G6 = np.zeros(T + 1, dtype=bool)
G6[1:] = G5[:-1] & (n6[1:] % 7 == 0)

program_outputs = np.column_stack((
    -1 + 5 * D, 3 + 3 * G5, -3 + 4 * E, 2 * G6
))

with np.load("/work/pass_1.npz") as saved:
    keys = [k for k in saved.files if k.endswith("outputs")]
    assert len(keys) == 1, saved.files
    observed = saved[keys[0]]
assert observed.shape == (1, 4097, 4)
errors = np.max(np.abs(observed[0] - program_outputs[:4097]), axis=0)
print("Pass 1 maximum absolute errors by output:", errors.tolist())
assert np.all(errors <= 1e-6)

for name, signal in [
    ("A", A), ("G4", G4), ("B", B), ("D", D),
    ("G5", G5), ("G6", G6), ("E", E)
]:
    events = np.flatnonzero(signal)
    print(name, "program event count:", len(events),
          "first events:", events[:4].tolist(),
          "successive spacings:", np.unique(np.diff(events)).tolist())
