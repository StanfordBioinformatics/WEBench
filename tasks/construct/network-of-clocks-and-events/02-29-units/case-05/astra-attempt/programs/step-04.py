# WHY: Compare EXECUTE's saved outputs against the program, without evaluating network weights.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    observed = data["answer__outputs"][0]

N = observed.shape[0]
t = np.arange(N, dtype=np.int64)
x1, x2, x3 = (5+t) % 7, (1+t) % 11, (3+t) % 12
m1, m2, m3 = x1 == 6, x2 == 10, x3 == 11
z1, z2, z3 = x1 == 0, x2 == 0, x3 == 0

def delayed_and(a, b):
    out = np.zeros(N, dtype=bool)
    out[1:] = a[:-1] & b[:-1]
    return out

def program_divider(events, initial, modulus):
    count = np.empty(N, dtype=np.int64)
    count[0] = initial
    count[1:] = initial + np.cumsum(events[:-1], dtype=np.int64)
    pulse = np.zeros(N, dtype=bool)
    pulse[1:] = events[:-1] & (count[1:] % modulus == 0)
    return pulse

A = delayed_and(m1, m2)
G4 = program_divider(A, 4, 7)
B = delayed_and(G4, z3)
G5 = program_divider(B, 2, 5)
G6 = program_divider(G5, 2, 5)
D = delayed_and(z1, z2)
E = delayed_and(G4, m3)

expected = np.column_stack((2*D, 3+4*E, 1+G5, -2+4*G6))
error = np.abs(observed - expected)
print("Compared steps:", N)
print("Maximum absolute error per output:", error.max(axis=0).tolist())
print("Entries exceeding 1e-6:", int(np.count_nonzero(error > 1e-6)))
print("Program pulse counts in tested window:",
      {name: int(signal.sum()) for name, signal in
       [("D", D), ("E", E), ("G4", G4), ("G5", G5), ("G6", G6)]})
