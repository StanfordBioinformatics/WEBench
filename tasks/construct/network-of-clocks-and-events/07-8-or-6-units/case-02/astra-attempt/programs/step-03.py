# WHY: Compare saved EXECUTE outputs with the program; no network is run here.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    observed = data["answer__outputs"][0]

t = np.arange(observed.shape[0], dtype=np.int64)
x1, x2, x3 = (6+t) % 8, (3+t) % 11, (3+t) % 9

def delay(a):
    return np.concatenate((np.zeros(1, dtype=a.dtype), a[:-1]))

def count_before(a):
    return np.cumsum(a, dtype=np.int64) - a.astype(np.int64)

A = delay((x1 == 0) & (x2 == 10))
G4 = delay(A) & ((1 + count_before(A)) % 7 == 0)
B = delay(G4 & (x3 == 8))
G5 = delay(B) & ((1 + count_before(B)) % 5 == 0)
G6 = delay(G5) & (count_before(G5) % 6 == 0)
D = delay((x1 == 7) & (x2 == 0))
E = delay(G4 & (x3 == 0))

expected = np.column_stack((1+4*D, 3+3*G6, 3+5*E, 1+5*G5))
error = np.abs(observed - expected)
print("Pass 1 maximum absolute error:", float(error.max()))
print("Steps compared:", len(t))
print("Program pulse counts [D, G6, E, G5]:",
      [int(s.sum()) for s in (D, G6, E, G5)])
assert np.array_equal(observed, expected)
