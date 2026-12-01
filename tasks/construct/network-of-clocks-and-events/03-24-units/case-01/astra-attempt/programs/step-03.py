# WHY: Compare existing EXECUTE outputs with the stated program, without
# computing network activations or selecting/modifying weights.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    actual = data["answer__outputs"][0]

T = actual.shape[0]
t = np.arange(T, dtype=np.int64)
x1, x2, x3 = t % 12, (4 + t) % 8, t % 13

def delayed_and(a, b):
    result = np.zeros(T, dtype=np.int64)
    result[1:] = a[:-1] * b[:-1]
    return result

def program_divider(events, modulus, initial):
    n = np.empty(T, dtype=np.int64)
    n[0] = initial
    n[1:] = initial + np.cumsum(events[:-1], dtype=np.int64)
    pulses = np.zeros(T, dtype=np.int64)
    pulses[1:] = events[:-1] * (n[1:] % modulus == 0)
    return pulses

A = delayed_and(x1 == 0, x2 == 0)
G4 = program_divider(A, 8, 4)
B = delayed_and(G4, x3 == 12)
G5 = program_divider(B, 5, 3)
G6 = program_divider(G5, 7, 3)
D = delayed_and(x1 == 11, x2 == 7)
E = delayed_and(G4, x3 == 0)

expected = np.column_stack((-2 + 4*D, 5*E, -2 + G5, -2 + 2*G6))
error = np.abs(actual - expected)
print("Compared steps:", T)
print("Maximum absolute error per output:", error.max(axis=0))
print("Entries exceeding 1e-6:", np.count_nonzero(error > 1e-6))
print("Program pulse counts (D, E, G5, G6):",
      tuple(int(s.sum()) for s in (D, E, G5, G6)))
