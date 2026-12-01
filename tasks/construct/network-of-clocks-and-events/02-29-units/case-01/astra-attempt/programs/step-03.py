# WHY: Validate the already-constructed candidate by comparing saved EXECUTE
# outputs against an independent evaluation of the specified program.
# This code does not run a network or change any weights.
import numpy as np

with np.load("/work/pass_1.npz") as saved:
    print("Saved result keys:", saved.files)
    observed = saved["answer__outputs"][0]

N = observed.shape[0]
t = np.arange(N, dtype=np.int64)
z1 = (t % 12 == 0)
m1 = (t % 12 == 11)
z2 = ((4 + t) % 8 == 0)
m2 = ((4 + t) % 8 == 7)
z3 = (t % 13 == 0)
m3 = (t % 13 == 12)

def delayed_and(left, right):
    result = np.zeros(N, dtype=np.int64)
    result[1:] = left[:-1] * right[:-1]
    return result

def specified_event_signal(source, initial_count, modulus):
    counts = np.empty(N, dtype=np.int64)
    counts[0] = initial_count
    counts[1:] = initial_count + np.cumsum(source[:-1], dtype=np.int64)
    result = np.zeros(N, dtype=np.int64)
    result[1:] = (source[:-1] == 1) & (counts[1:] % modulus == 0)
    return result

A = delayed_and(z1, z2)
G4 = specified_event_signal(A, 4, 8)
B = delayed_and(G4, m3)
G5 = specified_event_signal(B, 3, 5)
G6 = specified_event_signal(G5, 3, 7)
D = delayed_and(m1, m2)
E = delayed_and(G4, z3)

expected = np.column_stack((-2 + 4*D, 5*E, -2 + G5, -2 + 2*G6))
error = np.abs(observed - expected)
print("Compared steps:", N)
print("Maximum absolute error per output:", error.max(axis=0).tolist())
print("Exact equality:", np.array_equal(observed, expected))
print("Reference pulse counts (D, E, G5, G6):",
      [int(signal.sum()) for signal in (D, E, G5, G6)])
assert np.array_equal(observed, expected)
