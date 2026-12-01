# WHY: compare_pass_1 — compare EXECUTE's saved outputs against the program,
# without evaluating any network recurrence or modifying weights.
import numpy as np

with np.load("/work/pass_1.npz") as result:
    actual = result["answer__outputs"][0]

t = np.arange(actual.shape[0], dtype=np.int64)
x1, x2, x3 = (5 + t) % 7, (1 + t) % 11, (3 + t) % 12
m1, m2, m3 = x1 == 6, x2 == 10, x3 == 11
z1, z2, z3 = x1 == 0, x2 == 0, x3 == 0

def conjunction_delayed(a, b):
    out = np.zeros(t.size, dtype=np.int64)
    out[1:] = a[:-1] * b[:-1]
    return out

def program_event_filter(source, modulus, initial):
    out = np.zeros(t.size, dtype=np.int64)
    counts = initial + np.cumsum(source[:-1], dtype=np.int64)
    out[1:] = source[:-1] * (counts % modulus == 0)
    return out

A = conjunction_delayed(m1, m2)
G4 = program_event_filter(A, 7, 4)
B = conjunction_delayed(G4, z3)
G5 = program_event_filter(B, 5, 2)
G6 = program_event_filter(G5, 5, 2)
D = conjunction_delayed(z1, z2)
E = conjunction_delayed(G4, m3)

expected = np.column_stack((2*D, 3+4*E, 1+G5, -2+4*G6))
error = np.abs(actual - expected)
print("Compared steps:", actual.shape[0])
print("Maximum absolute error:", error.max())
print("Exact match:", np.array_equal(actual, expected))
print("Reference pulse counts D,E,G5,G6:",
      [int(signal.sum()) for signal in (D, E, G5, G6)])
assert np.array_equal(actual, expected)
