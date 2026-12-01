# WHY: Check already-built candidate outputs against the task's program.
# Only the reference program is evaluated here, not the neural network.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    print("Result keys:", data.files)
    observed = data["answer__outputs"][0]

N = len(observed)
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = t % 12, (4 + t) % 8, t % 13

def delayed_and(a, b):
    result = np.zeros(N, dtype=bool)
    result[1:] = a[:-1] & b[:-1]
    return result

def event_gate(events, initial_count, modulus):
    counts = np.empty(N, dtype=np.int64)
    counts[0] = initial_count
    counts[1:] = initial_count + np.cumsum(events[:-1], dtype=np.int64)
    result = np.zeros(N, dtype=bool)
    result[1:] = events[:-1] & (counts[1:] % modulus == 0)
    return result

A = delayed_and(x1 == 0, x2 == 0)
G4 = event_gate(A, 4, 8)
B = delayed_and(G4, x3 == 12)
G5 = event_gate(B, 3, 5)
G6 = event_gate(G5, 3, 7)
D = delayed_and(x1 == 11, x2 == 7)
E = delayed_and(G4, x3 == 0)

expected = np.column_stack((-2 + 4*D, 5*E, -2 + G5, -2 + 2*G6))
error = np.abs(observed - expected)
print("Compared steps:", N)
print("Maximum absolute error:", float(error.max()))
print("Mismatched entries:", int(np.count_nonzero(error)))
print("Reference pulse counts D,E,G5,G6:",
      [int(s.sum()) for s in (D, E, G5, G6)])
