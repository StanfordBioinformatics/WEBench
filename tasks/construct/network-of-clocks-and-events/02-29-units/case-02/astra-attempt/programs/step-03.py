# WHY: Compare the saved EXECUTE outputs with a direct evaluation of the specified program.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    print("Saved result keys:", data.files)
    actual = data["answer__outputs"][0]

n = actual.shape[0]
t = np.arange(n, dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (3+t) % 9
z1, z2, z3 = (x1 == 0), (x2 == 0), (x3 == 0)
m1, m2, m3 = (x1 == 7), (x2 == 10), (x3 == 8)

def delayed_and(a, b):
    result = np.zeros(n, dtype=np.int64)
    result[1:] = a[:-1] * b[:-1]
    return result

def specified_event_gate(event, modulus, offset):
    previous = np.zeros(n, dtype=np.int64)
    previous[1:] = event[:-1]
    count = offset + np.cumsum(previous, dtype=np.int64)
    return previous * (count % modulus == 0)

A = delayed_and(z1, m2)
G4 = specified_event_gate(A, 7, 1)
B = delayed_and(G4, m3)
G5 = specified_event_gate(B, 5, 1)
G6 = specified_event_gate(G5, 6, 0)
D = delayed_and(m1, z2)
E = delayed_and(G4, z3)
expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))

error = np.abs(actual - expected)
print("Steps checked: 0 through", n-1)
print("Maximum absolute error per output:", error.max(axis=0))
print("Number of entries exceeding 1e-6:", np.count_nonzero(error > 1e-6))
print("Program pulse counts [D, G6, E, G5]:",
      [int(signal.sum()) for signal in (D, G6, E, G5)])
