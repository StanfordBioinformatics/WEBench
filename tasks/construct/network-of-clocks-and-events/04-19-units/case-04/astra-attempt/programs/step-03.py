# WHY: Compare saved EXECUTE outputs against signals calculated from the
# task's program. This is verification only, not weight fitting.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    print("Returned arrays:", f.files)
    actual = f["answer__outputs"][0]

T = actual.shape[0]
t = np.arange(T, dtype=np.int64)
x1, x2, x3 = (5+t) % 8, (2+t) % 6, (13+t) % 14
z1, z2, z3 = x1 == 0, x2 == 0, x3 == 0
m1, m2, m3 = x1 == 7, x2 == 5, x3 == 13

def delayed_and(a, b):
    result = np.zeros(T, dtype=np.int64)
    result[1:] = a[:-1] * b[:-1]
    return result

def program_divider(event, modulus, offset):
    n = offset + np.cumsum(event, dtype=np.int64) - event
    result = np.zeros(T, dtype=np.int64)
    result[1:] = event[:-1] * (n[1:] % modulus == 0)
    return result

A = delayed_and(z1, m2)
G4 = program_divider(A, 6, 3)
B = delayed_and(G4, z3)
G5 = program_divider(B, 7, 0)
G6 = program_divider(G5, 7, 1)
D = delayed_and(m1, z2)
E = delayed_and(G4, m3)
expected = np.column_stack((-1+5*D, 3+3*G5, -3+4*E, 2*G6))

error = np.abs(actual - expected)
print("Compared steps:", T)
print("Maximum absolute error per output:", error.max(axis=0).tolist())
print("Exact equality:", np.array_equal(actual, expected))
print("Reference pulse counts D, G5, E, G6:",
      [int(v.sum()) for v in (D, G5, E, G6)])
assert np.array_equal(actual, expected)
